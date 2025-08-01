from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticToolsParser
from langchain_google_genai import ChatGoogleGenerativeAI

from schemas.schemas import AnswerQuestion

load_dotenv()

thread_config = {"configurable": {"thread_id": "1"}}
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
parser_pydantic = PydanticToolsParser(tools=[AnswerQuestion])


