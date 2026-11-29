from types import SimpleNamespace
from review_reply.workflow import build_workflow, SentimentSchema, DiagnosisSchema


class FakeModel:
    def __init__(self, sentiment):
        self.sentiment = sentiment
        self.calls = []

    def with_structured_output(self, schema):
        def invoke(prompt):
            self.calls.append(schema.__name__)
            if schema is SentimentSchema:
                return SentimentSchema(sentiment=self.sentiment)
            return DiagnosisSchema(issue_type="Bug", tone="frustrated", urgency="high")
        return SimpleNamespace(invoke=invoke)

    def invoke(self, prompt):
        self.calls.append("reply")
        return SimpleNamespace(content="Example reply")


def test_positive_route():
    model = FakeModel("positive")
    result = build_workflow(model=model).invoke({"review": "Great app!"})
    assert result["sentiment"] == "positive"
    assert "diagnosis" not in result
    assert result["response"] == "Example reply"
    assert model.calls == ["SentimentSchema", "reply"]


def test_negative_route():
    model = FakeModel("negative")
    result = build_workflow(model=model).invoke({"review": "App crashes"})
    assert result["diagnosis"]["issue_type"] == "Bug"
    assert result["response"] == "Example reply"
    assert model.calls == ["SentimentSchema", "DiagnosisSchema", "reply"]
