import os
import json
import logging
from copy import deepcopy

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
                "Could not initialize the Qwen3 tokenizer. "
                f"Original error: {error}"
            ) from error

        logger.info(
            "Qwen3 tokenizer initialized successfully."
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

    def truncate_text(self, text, max_tokens):

        if not text or max_tokens <= 0:
            return ""

        encoding = self.tokenizer.encode(text)
        token_ids = encoding.ids

        if len(token_ids) <= max_tokens:
            return text

        truncated = self.tokenizer.decode(
            token_ids[:max_tokens]
        )

        return (
            truncated.rstrip()
            + "\n\n[Text truncated to fit the context budget.]"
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
    # TOOL RESULT FITTING
    # =========================================

    def fit_tool_result(
        self,
        messages,
        tool_call_id,
        result,
        tools
    ):

        result = deepcopy(result)

        def serialize(candidate):

            return json.dumps(
                candidate,
                ensure_ascii=False
            )

        def fits(candidate):

            candidate_content = serialize(candidate)

            existing_research_tokens = sum(
                self.count_tokens(
                    message.get("content", "")
                )
                for message in messages
                if message.get("role") == "tool"
            )

            research_tokens = (
                existing_research_tokens
                + self.count_tokens(candidate_content)
            )

            if research_tokens > self.research_budget:
                return False

            candidate_message = {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": candidate_content
            }

            total = self.count_request(
                messages + [candidate_message],
                tools
            )

            return total <= self.max_input_tokens

        # First attempt: complete research result.

        if fits(result):

            logger.info(
                "[CONTEXT] Full tool result fits."
            )

            return serialize(result)

        logger.warning(
            "[CONTEXT] Reducing tool result to fit context."
        )

        # =====================================
        # STRUCTURED EXTRACTED SOURCES
        # =====================================

        extracted = result.get("extracted_sources")

        if isinstance(extracted, list) and extracted:

            def candidate_with_page_limit(page_limit):

                candidate = deepcopy(result)

                for source in candidate["extracted_sources"]:

                    original = source.get("content", "")

                    if not original:
                        continue

                    token_ids = self.tokenizer.encode(
                        original
                    ).ids

                    if len(token_ids) > page_limit:

                        source["content"] = (
                            self.tokenizer.decode(
                                token_ids[:page_limit]
                            ).rstrip()
                        )

                        source["context_truncated"] = True

                        source["content"] += (
                            "\n\n[Article content shortened "
                            "to fit the model's context budget.]"
                        )

                    else:

                        source["context_truncated"] = False

                return candidate

            all_lengths = [
                self.count_tokens(
                    source.get("content", "")
                )
                for source in extracted
            ]

            low = 0
            high = max(all_lengths, default=0)

            best = None

            while low <= high:

                middle = (low + high) // 2

                candidate = candidate_with_page_limit(
                    middle
                )

                if fits(candidate):

                    best = candidate
                    low = middle + 1

                else:

                    high = middle - 1

            if best is not None:

                logger.info(
                    "[CONTEXT] Structured extraction reduced "
                    "to fit the context budget."
                )

                return serialize(best)

            # Keep bibliographical metadata if article text
            # cannot fit at all.

            candidate = deepcopy(result)

            for source in candidate["extracted_sources"]:

                source["content"] = ""
                source["context_truncated"] = True
                source["content_omitted"] = True

            candidate["context_warning"] = (
                "Article text was omitted because the remaining "
                "context budget was insufficient."
            )

            if fits(candidate):
                return serialize(candidate)

        # =====================================
        # DIRECT WEBPAGE EXTRACTION
        # =====================================

        original_content = result.get("content")

        if isinstance(original_content, str) and original_content:

            token_ids = self.tokenizer.encode(
                original_content
            ).ids

            low = 0
            high = len(token_ids)

            best = None

            marker = (
                "\n\n[Article content shortened "
                "to fit the context budget.]"
            )

            while low <= high:

                middle = (low + high) // 2

                candidate = deepcopy(result)

                shortened = self.tokenizer.decode(
                    token_ids[:middle]
                )

                candidate["content"] = shortened

                if middle < len(token_ids):

                    candidate["content"] += marker
                    candidate["truncated"] = True
                    candidate["context_truncated"] = True

                if fits(candidate):

                    best = candidate
                    low = middle + 1

                else:

                    high = middle - 1

            if best is not None:
                return serialize(best)

        # =====================================
        # SEARCH-ONLY SNIPPETS
        # =====================================

        for snippet_limit in (300, 150, 75, 20, 0):

            candidate = deepcopy(result)

            for key in (
                "search_only_sources",
                "results"
            ):

                for source in candidate.get(key, []):

                    if isinstance(source.get("snippet"), str):

                        source["snippet"] = (
                            source["snippet"][:snippet_limit]
                        )

            while True:

                if fits(candidate):

                    logger.info(
                        "[CONTEXT] Search metadata fitted."
                    )

                    return serialize(candidate)

                search_sources = candidate.get(
                    "search_only_sources",
                    []
                )

                if not search_sources:
                    break

                search_sources.pop()

        # =====================================
        # METADATA-ONLY FALLBACK
        # =====================================

        candidate = deepcopy(result)

        if isinstance(candidate.get("extracted_sources"), list):

            for source in candidate["extracted_sources"]:

                source["content"] = ""
                source["content_omitted"] = True
                source["context_truncated"] = True

        if isinstance(candidate.get("content"), str):
            candidate["content"] = ""

        candidate["context_warning"] = (
            "Research content could not fit into the remaining "
            "context. Only available metadata was retained."
        )

        if fits(candidate):
            return serialize(candidate)

        raise ContextWindowError(
            "Insufficient context capacity for the research result."
        )
