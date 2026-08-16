import os

from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wiki_tool, save_tool

try:
    from langchain_anthropic import ChatAnthropic
except ImportError:  # pragma: no cover
    ChatAnthropic = None

try:
    from langchain_openai import ChatOpenAI
except ImportError:  # pragma: no cover
    ChatOpenAI = None

load_dotenv()


class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]


def get_llm():
    openrouter_key = (
        os.getenv("OPENROUTER_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("ANTHROPIC_AUTH_TOKEN")
    )
    anthropic_key = os.getenv(
        "ANTHROPIC_AUTH_TOKEN") or os.getenv("ANTHROPIC_API_KEY")

    # OpenRouter keys are sk-or-* and should be used with the OpenAI-compatible client.
    if openrouter_key and str(openrouter_key).startswith("sk-or-"):
        if not ChatOpenAI:
            raise RuntimeError(
                "The OpenAI-compatible client is not installed.")
        return ChatOpenAI(
            api_key=openrouter_key,
            base_url=os.getenv("OPENROUTER_BASE_URL",
                               "https://openrouter.ai/api/v1"),
            model=os.getenv("OPENROUTER_MODEL", os.getenv(
                "ANTHROPIC_MODEL", "meta-llama/llama-3.3-70b-instruct:free")),
            temperature=0,
        )

    if ChatAnthropic and anthropic_key:
        return ChatAnthropic(
            api_key=anthropic_key,
            base_url=os.getenv("ANTHROPIC_BASE_URL",
                               "https://api.anthropic.com"),
            model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20240620"),
            temperature=0,
        )

    if ChatOpenAI and openrouter_key:
        return ChatOpenAI(
            api_key=openrouter_key,
            base_url=os.getenv("OPENROUTER_BASE_URL",
                               "https://openrouter.ai/api/v1"),
            model=os.getenv("OPENROUTER_MODEL",
                            "meta-llama/llama-3.3-70b-instruct:free"),
            temperature=0,
        )

    raise RuntimeError(
        "No valid LLM API key configured. Set OPENROUTER_API_KEY or ANTHROPIC_AUTH_TOKEN in your environment or .env file."
    )


llm = get_llm()
selected_model = llm.model_name if hasattr(llm, "model_name") else llm.model
print(f"Using LLM model: {selected_model}")

parser = PydanticOutputParser(pydantic_object=ResearchResponse)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a research assistant that will help generate a research paper.
            Answer the user query and use neccessary tools. 
            Wrap the output in this format and provide no other text\n{format_instructions}
            """,
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

tools = [search_tool, wiki_tool, save_tool]
agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=tools
)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
query = input("What can i help you research? ")
raw_response = agent_executor.invoke({"query": query})

try:
    output = raw_response.get("output")
    if isinstance(output, list):
        text = output[0].get("text") if output and isinstance(
            output[0], dict) else str(output[0])
    elif isinstance(output, dict):
        text = output.get("content") or output.get("text") or str(output)
    else:
        text = str(output)

    structured_response = parser.parse(text)
    print(structured_response)
except Exception as e:
    print("Error parsing response", e, "Raw Response - ", raw_response)
