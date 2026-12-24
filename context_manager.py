import os
import json
import logging
from collections import Counter

from tokenizers import Tokenizer


logger = logging.getLogger("Vladimir.Context")


class ContextWindowError(Exception):
    """Raised when a request cannot safely fit in the model context."""


class ContextManager:

    def __init__(self):

        self.tokenizer_id = os.getenv(
            "QWEN_TOKENIZER_ID",
            "Qwen/Qwen3-4B"
        )

        self.context_limit = int(
            os.getenv("LM_CONTEXT_TOKENS", "8192")
        )

        self.output_reserve = int(
            os.getenv("LM_OUTPUT_TOKENS", "1600")
        )

        self.safety_margin = int(
            os.getenv("LM_CONTEXT_SAFETY_MARGIN", "500")
        )

        self.history_budget = int(
            os.getenv("LM_HISTORY_TOKEN_BUDGET", "1000")
        )

        self.research_budget = int(
            os.getenv("LM_RESEARCH_TOKEN_BUDGET", "2600")
        )

        self.tokenizer = None

        self.max_input_tokens = (
            self.context_limit
            - self.output_reserve
            - self.safety_margin
        )

        if self.max_input_tokens <= 0:
            raise ValueError(
                "Invalid context configuration."
            )

    # =========================================
    # INITIALIZATION
    # =========================================

    def initialize(self):

        if self.tokenizer is not None:
            return

        logger.info(
            "Loading tokenizer: %s",
            self.tokenizer_id
        )

        try:

            # Load the tokenizer configuration.
            tokenizer_spec = Tokenizer.from_pretrained(
                self.tokenizer_id
            )

            # Tokenizers 1.0 separates the editable tokenizer
            # configuration from its compiled encoder.
            #
            # Older 0.x versions still expose encode/decode
            # directly, so this supports both APIs.

            compile_method = getattr(
                tokenizer_spec,
                "compile",
                None
            )

            if callable(compile_method):

                self.tokenizer = compile_method()

                logger.info(
                    "Tokenizer compiled successfully."
                )

            else:

                self.tokenizer = tokenizer_spec

                logger.info(
                    "Using legacy Tokenizers API."
                )

            # Verify that the resulting object supports
            # the methods required by this context manager.

            if not callable(
                getattr(self.tokenizer, "encode", None)
            ):
                raise RuntimeError(
                    "The loaded tokenizer does not support encode()."
                )

            if not callable(
                getattr(self.tokenizer, "decode", None)
            ):
                raise RuntimeError(
                    "The loaded tokenizer does not support decode()."
                )

        except Exception as error:

            raise RuntimeError(
                "Could not initialize the Qwen tokenizer. "
                f"Original error: {error}"
            ) from error

        logger.info(
            "Qwen tokenizer initialized successfully."
        )

        logger.info(
            "Context limit: %s tokens.",
            self.context_limit
        )

        logger.info(
            "Maximum input budget: %s tokens.",
            self.max_input_tokens
        )

    # =========================================
    # TOKEN COUNTING
    # =========================================

    def count_tokens(self, text):

        if self.tokenizer is None:
            raise RuntimeError(
                "Context tokenizer has not been initialized."
            )

        if not isinstance(text, str):
            text = str(text)

        return len(
            self.tokenizer.encode(text).ids
        )

    # =========================================
    # COMPLETE REQUEST COUNTING
    # =========================================

    def count_request(self, messages, tools=None):

        total = 64

        for message in messages:

            total += 12

            for key in (
                "role",
                "name",
                "tool_call_id",
                "content"
            ):

                value = message.get(key)

                if value is not None:

                    if isinstance(value, str):
                        total += self.count_tokens(value)

                    else:
                        total += self.count_tokens(
                            json.dumps(
                                value,
                                ensure_ascii=False
                            )
                        )

            if message.get("tool_calls"):

                total += self.count_tokens(
                    json.dumps(
                        message["tool_calls"],
                        ensure_ascii=False
                    )
                )

        if tools:

            total += self.count_tokens(
                json.dumps(
                    tools,
                    ensure_ascii=False
                )
            )

        return total

    # =========================================
    # HISTORY SELECTION
    # =========================================

    def build_messages(
        self,
        system_content,
        history,
        current_prompt,
        tools
    ):

        base_messages = [
            {
                "role": "system",
                "content": system_content
            },
            {
                "role": "user",
                "content": current_prompt
            }
        ]

        base_tokens = self.count_request(
            base_messages,
            tools
        )

        if base_tokens > self.max_input_tokens:

            raise ContextWindowError(
                "System instructions and current question exceed "
                "the available input budget."
            )

        available_for_history = min(
            self.history_budget,
            max(
                0,
                self.max_input_tokens
                - self.research_budget
                - base_tokens
            )
        )

        selected_history = []
        history_tokens = 0

        # Preserve complete user/assistant exchanges.

        pairs = []

        for index in range(0, len(history) - 1, 2):

            pair = history[index:index + 2]

            if (
                len(pair) == 2
                and pair[0].get("role") == "user"
                and pair[1].get("role") == "assistant"
            ):

                pairs.append(pair)

        # Start with the newest exchanges.

        for pair in reversed(pairs):

            candidate_history = pair + selected_history

            candidate_messages = [
                base_messages[0],
                *candidate_history,
                base_messages[1]
            ]

            candidate_count = self.count_request(
                candidate_messages,
                tools
            )

            additional_tokens = (
                candidate_count
                - base_tokens
                - history_tokens
            )

            if (
                candidate_count
                <= self.max_input_tokens - self.research_budget
                and history_tokens + additional_tokens
                <= available_for_history
            ):

                selected_history = candidate_history

                history_tokens += additional_tokens

            else:
                break

        messages = [
            base_messages[0],
            *selected_history,
            base_messages[1]
        ]

        logger.info(
            "[CONTEXT] Base request: %s tokens.",
            base_tokens
        )

        logger.info(
            "[CONTEXT] Conversation history: %s tokens.",
            history_tokens
        )

        logger.info(
            "[CONTEXT] Retained history messages: %s.",
            len(selected_history)
        )

        logger.info(
            "[CONTEXT] Research budget: %s tokens.",
            self.research_budget
        )

        return messages

    # =========================================
    # EVIDENCE FITTING
    # =========================================

    def fit_passages(self, passages, render, build_messages):

        """Drop the lowest-ranked whole passages until the request fits.

        A source keeps its last passage until every source is down to one.
        Returns the passages that remain, which may be none.
        """

        kept = sorted(passages, key=lambda item: item["rank"])

        while kept:

            text = render(kept)

            if (
                self.count_tokens(text) <= self.research_budget
                and self.count_request(build_messages(text))
                <= self.max_input_tokens
            ):
                break

            counts = Counter(item["source_id"] for item in kept)

            removable = [
                item for item in kept
                if counts[item["source_id"]] > 1
            ] or kept

            kept.remove(removable[-1])

        if len(kept) < len(passages):

            logger.warning(
                "[CONTEXT] Dropped %s of %s passages to fit.",
                len(passages) - len(kept),
                len(passages)
            )

        return kept
