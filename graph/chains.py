from datetime import datetime

from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda

from config.reflexion_agent_config import llm, parser_pydantic
from schemas.schemas import AnswerQuestion, ReviseAnswer

def convert_messages_to_dict(messages):
    return {"messages": messages}

actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are expert researcher.
                Current time: {time}
                
                1. {first_instruction}
                2. Reflect and critique your answer in two parts:
                    a. 'missing': what is lacking in the answer.
                    b. 'superfluous': what should be removed or shortened.
                3. Recommend 1-3 search queries.
                
                Return your response in this structured format:
                {{"answer": "...",
                    "reflection": {{
                        "missing": "...",
                        "superfluous": "..."
                }},
            """,
        ),
        MessagesPlaceholder(variable_name="messages"),
        ("system", "Answer the user's question above using the required format."),
    ]
).partial(
    time=lambda: datetime.now().isoformat(),
)

revise_instructions = """
    Revise your previous answer using the new information.
    - You should use the previous critique to add important information to your answer
    - You MUST include numerical citations in your previous answer to ensure it can be verified.
    - Add a "References" section to the bottom of your answer ( which does not count toward the word limit). The "References" section will have links like:
        - [1] https://example.com
        - [2] https://another-example.com
    - You should use the previous critique to remove superfluous information from your answer and make SURE it is not more than 250 words
"""

first_responder = RunnableLambda(convert_messages_to_dict) | actor_prompt_template.partial(
    first_instruction="Provide a detailed ~250 word answer"
) | llm.bind_tools(tools=[AnswerQuestion], tool_choice="AnswerQuestion")

reviser = RunnableLambda(convert_messages_to_dict) | actor_prompt_template.partial(
    first_instruction=revise_instructions
) | llm.bind_tools(tools=[ReviseAnswer], tool_choice="ReviseAnswer")
