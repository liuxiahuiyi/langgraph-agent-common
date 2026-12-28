"""Edge-case tests for ``test/model_config.py`` (the example agent's model builder).

These live in ``test/`` because ``langgraph-agent-common`` is a serving framework: the
servers never call a model directly, so model construction belongs to the example, not the
library. No network access is needed - ``BaseChatOpenAI`` is constructed but never invoked.
"""

from __future__ import annotations

import pytest

from model_config import (
    DEFAULT_MODEL_NAME,
    ENV_API_KEY,
    ENV_BASE_URL,
    ENV_EXTRA_HEADERS,
    ENV_MODEL_NAME,
    build_model_from_env,
    extra_headers_from_env,
    parse_extra_headers,
)

BASE_ENV = {ENV_API_KEY: "sk-test", ENV_BASE_URL: None, ENV_MODEL_NAME: None, ENV_EXTRA_HEADERS: None}


def clear_model_env(monkeypatch):
    for name in (ENV_API_KEY, ENV_BASE_URL, ENV_MODEL_NAME, ENV_EXTRA_HEADERS):
        monkeypatch.delenv(name, raising=False)


def set_model_env(monkeypatch, **kw):
    clear_model_env(monkeypatch)
    for name, value in kw.items():
        if value is not None:
            monkeypatch.setenv(name, value)


# --------------------------------------------------------------------------
# parse_extra_headers
# --------------------------------------------------------------------------


class TestParseExtraHeaders:
    def test_none_gives_empty_dict(self):
        assert parse_extra_headers(None) == {}

    @pytest.mark.parametrize("raw", ["", "   ", ",", ",,", "\n\n", " , \n , "])
    def test_empty_input_gives_empty_dict(self, raw):
        assert parse_extra_headers(raw) == {}

    def test_single_pair(self):
        assert parse_extra_headers("X-Model-Provider-Id:acme") == {"X-Model-Provider-Id": "acme"}

    def test_multiple_pairs_comma_separated(self):
        assert parse_extra_headers("A:1,B:2,C:3") == {"A": "1", "B": "2", "C": "3"}

    def test_multiple_pairs_newline_separated(self):
        assert parse_extra_headers("A:1\nB:2") == {"A": "1", "B": "2"}

    def test_crlf_newlines_are_supported(self):
        assert parse_extra_headers("A:1\r\nB:2\r\nC:3") == {"A": "1", "B": "2", "C": "3"}

    def test_lone_cr_is_supported(self):
        assert parse_extra_headers("A:1\rB:2") == {"A": "1", "B": "2"}

    def test_whitespace_around_names_and_values_is_trimmed(self):
        assert parse_extra_headers("  X-A :  1  ,   X-B:  two   ") == {"X-A": "1", "X-B": "two"}

    def test_empty_entries_are_skipped(self):
        assert parse_extra_headers("A:1,,  ,B:2,") == {"A": "1", "B": "2"}

    def test_only_the_first_colon_is_the_separator(self):
        assert parse_extra_headers("X-Url:https://example.com:8443/path") == {
            "X-Url": "https://example.com:8443/path"
        }

    def test_value_may_be_empty(self):
        assert parse_extra_headers("X-Empty:") == {"X-Empty": ""}

    def test_value_with_spaces_inside_is_preserved(self):
        assert parse_extra_headers("X-Note:hello there world") == {"X-Note": "hello there world"}

    def test_non_ascii_name_and_value(self):
        assert parse_extra_headers("X-名称:值") == {"X-名称": "值"}

    def test_duplicate_names_last_one_wins(self):
        assert parse_extra_headers("A:1,A:2") == {"A": "2"}

    def test_name_without_colon_raises(self):
        with pytest.raises(ValueError, match="Malformed header entry 'no-colon'"):
            parse_extra_headers("no-colon")

    def test_second_entry_without_colon_raises(self):
        with pytest.raises(ValueError, match="Malformed header entry 'bad'"):
            parse_extra_headers("A:1,bad,B:2")

    def test_empty_name_raises(self):
        with pytest.raises(ValueError, match="header name is empty"):
            parse_extra_headers(":value")

    def test_whitespace_only_name_raises(self):
        with pytest.raises(ValueError, match="header name is empty"):
            parse_extra_headers("   :value")

    def test_error_message_names_the_environment_variable(self):
        with pytest.raises(ValueError, match=ENV_EXTRA_HEADERS):
            parse_extra_headers("broken")


# --------------------------------------------------------------------------
# extra_headers_from_env
# --------------------------------------------------------------------------


class TestExtraHeadersFromEnv:
    def test_absent_env_var_gives_empty_dict(self, monkeypatch):
        monkeypatch.delenv(ENV_EXTRA_HEADERS, raising=False)
        assert extra_headers_from_env() == {}

    def test_reads_the_environment_variable(self, monkeypatch):
        monkeypatch.setenv(ENV_EXTRA_HEADERS, "X-A:1,X-B:2")
        assert extra_headers_from_env() == {"X-A": "1", "X-B": "2"}

    def test_explicit_raw_argument_overrides_the_environment(self, monkeypatch):
        monkeypatch.setenv(ENV_EXTRA_HEADERS, "X-From-Env:env")
        assert extra_headers_from_env("X-Arg:arg") == {"X-Arg": "arg"}

    def test_explicit_none_means_read_the_environment(self, monkeypatch):
        monkeypatch.setenv(ENV_EXTRA_HEADERS, "X-From-Env:env")
        assert extra_headers_from_env(None) == {"X-From-Env": "env"}

    def test_explicit_empty_string_overrides_the_environment(self, monkeypatch):
        monkeypatch.setenv(ENV_EXTRA_HEADERS, "X-From-Env:env")
        assert extra_headers_from_env("") == {}

    def test_malformed_environment_raises(self, monkeypatch):
        monkeypatch.setenv(ENV_EXTRA_HEADERS, "oops")
        with pytest.raises(ValueError):
            extra_headers_from_env()


# --------------------------------------------------------------------------
# build_model_from_env
# --------------------------------------------------------------------------


class TestBuildModelFromEnv:
    def test_missing_api_key_raises_runtime_error(self, monkeypatch):
        clear_model_env(monkeypatch)
        with pytest.raises(RuntimeError, match=f"{ENV_API_KEY} is not set"):
            build_model_from_env()

    def test_error_message_is_actionable(self, monkeypatch):
        clear_model_env(monkeypatch)
        with pytest.raises(RuntimeError, match="OpenAI-compatible endpoint"):
            build_model_from_env()

    def test_defaults(self, monkeypatch):
        set_model_env(monkeypatch, **{ENV_API_KEY: "sk-test"})
        m = build_model_from_env()
        assert m.model_name == DEFAULT_MODEL_NAME
        assert m.temperature == 0
        assert m.top_p == 0.6
        assert m.request_timeout == 20
        assert m.max_retries == 3
        assert m.openai_api_base is None
        assert not m.default_headers

    def test_model_name_from_environment(self, monkeypatch):
        set_model_env(monkeypatch, **{ENV_API_KEY: "sk-test", ENV_MODEL_NAME: "my-model"})
        assert build_model_from_env().model_name == "my-model"

    def test_empty_model_name_falls_back_to_default(self, monkeypatch):
        set_model_env(monkeypatch, **{ENV_API_KEY: "sk-test", ENV_MODEL_NAME: ""})
        assert build_model_from_env().model_name == DEFAULT_MODEL_NAME

    def test_base_url_from_environment(self, monkeypatch):
        set_model_env(monkeypatch, **{ENV_API_KEY: "sk-test", ENV_BASE_URL: "https://gw.example/v1"})
        assert build_model_from_env().openai_api_base == "https://gw.example/v1"

    def test_extra_headers_from_environment(self, monkeypatch):
        set_model_env(
            monkeypatch,
            **{ENV_API_KEY: "sk-test", ENV_EXTRA_HEADERS: "X-Model-Provider-Id:acme,X-Trace:1"},
        )
        assert build_model_from_env().default_headers == {"X-Model-Provider-Id": "acme", "X-Trace": "1"}

    def test_extra_headers_absent_gives_no_default_headers(self, monkeypatch):
        set_model_env(monkeypatch, **{ENV_API_KEY: "sk-test"})
        assert not build_model_from_env().default_headers

    def test_malformed_extra_headers_raise_value_error(self, monkeypatch):
        set_model_env(monkeypatch, **{ENV_API_KEY: "sk-test", ENV_EXTRA_HEADERS: "broken"})
        with pytest.raises(ValueError):
            build_model_from_env()

    def test_overrides_take_precedence_over_the_environment(self, monkeypatch):
        set_model_env(
            monkeypatch,
            **{ENV_API_KEY: "sk-test", ENV_MODEL_NAME: "env-model", ENV_BASE_URL: "https://env/v1"},
        )
        m = build_model_from_env(model_name="kw-model", temperature=0.7, max_retries=9)
        assert m.model_name == "kw-model"
        assert m.temperature == 0.7
        assert m.max_retries == 9

    def test_full_gateway_configuration(self, monkeypatch):
        set_model_env(
            monkeypatch,
            **{
                ENV_API_KEY: "sk-test",
                ENV_BASE_URL: "https://gw.internal/v1",
                ENV_MODEL_NAME: "some-model",
                ENV_EXTRA_HEADERS: "X-Model-Provider-Id:acme",
            },
        )
        m = build_model_from_env()
        assert m.openai_api_base == "https://gw.internal/v1"
        assert m.model_name == "some-model"
        assert m.default_headers == {"X-Model-Provider-Id": "acme"}

    def test_model_is_a_base_chat_openai(self, monkeypatch):
        from langchain_openai.chat_models.base import BaseChatOpenAI

        set_model_env(monkeypatch, **{ENV_API_KEY: "sk-test"})
        assert isinstance(build_model_from_env(), BaseChatOpenAI)
