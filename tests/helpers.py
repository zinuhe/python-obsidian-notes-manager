from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


def parts_of(messages: list[ModelMessage], kind: type) -> list:
    return [part for message in messages for part in message.parts if isinstance(part, kind)]


# When a tool or the output validator raises ModelRetry, PydanticAI sends the model a tool return
# with outcome "retried" whose content is the message. Successful tool returns have another outcome.
def retries_in(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [part for part in parts_of(messages, ToolReturnPart) if part.outcome == "retried"]


def returns_in(messages: list[ModelMessage]) -> dict:
    return {
        part.tool_name: part.content
        for part in parts_of(messages, ToolReturnPart)
        if part.outcome != "retried"
    }


def final_answer(info: AgentInfo, **fields) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, fields)])


# A fake model that behaves like a good one on the fixture vault: it searches, reads the Ollama
# note and answers citing it. Used where a test needs a working agent but not a real model.
def ollama_model() -> FunctionModel:
    def scripted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = returns_in(messages)
        if "search_notes" not in returns:
            return ModelResponse(parts=[ToolCallPart("search_notes", {"query": "ollama"})])
        if "read_note" not in returns:
            return ModelResponse(
                parts=[ToolCallPart("read_note", {"path": "Projects/Ollama setup.md"})]
            )
        return final_answer(
            info,
            answer="Models stay loaded for 5 minutes; change it with OLLAMA_KEEP_ALIVE.",
            sources=["Projects/Ollama setup.md"],
        )

    return FunctionModel(scripted)
