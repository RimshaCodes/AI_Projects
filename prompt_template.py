import dotenv
import os
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field


dotenv.load_dotenv()


class User(BaseModel):
    name: str = Field(description="The name of the user")
    age: int = Field(description="The age of the user")
    compaines: list[str] = Field(
        description="The companies associated of the user")
    net_worth: str = Field(description="The net_worth of the user")


class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.1
        )

    def chat(self):
        #  Prompt Template example
        # template = '''Dear {user_name}
        # Apologizing for the bad experience, we will set an appoitment to further discuss your problem.

        # Sincerely
        # {brand_name}
        # '''

        # prompt = PromptTemplate(
        #     input_variables=['user_name', 'brand_name'], template=template)
        # result = prompt.format(user_name='Alex', brand_name='RimshaCodes')
        # print(result)

        # messages = prompt.format_messages(
        #     origin='English',
        #     to='urdu',
        #     input='I love u'
        # )

        # print(messages)

        # end

        # history = [
        #     HumanMessage('I am tired'),
        #     AIMessage('>>>Mai thaki hue hun<<<'),
        #     HumanMessage('I hate u '),
        #     AIMessage('>>>Mai tum sy nafrat krti hun<<<'),

        # ]

        # prompt = ChatPromptTemplate.from_messages([
        #     ('system', 'You are a translator from {origin} to {to}'),
        #     MessagesPlaceholder(variable_name='conversation_history'),
        #     ('human', '{input}')
        # ])

        # chain = prompt | self.llm

        # response = chain.invoke(
        #     {
        #         'conversation_history': history,
        #         'input': 'I love u',
        #         'origin': 'English',
        #         'to': 'Roman Urdu',

        #     }
        # )

        # print(response.content)

        structured_llm = self.llm.with_structured_output(
            User, method='json_schema')

        response = structured_llm.invoke("Elon Reeve Musk (/ˈiːlɒn/ ⓘ EE-lon; born June 28, 1971) is an industrialist. He is the chief executive officer (CEO) and largest shareholder of Tesla and SpaceX and has been the wealthiest person in the world since 2025, briefly becoming the only trillionaire (in terms of US dollars) in June 2026; as of November 2026, Forbes estimates his net worth to be $849.7 billion.")
        print(response)


def main():
    agent = Agent()
    agent.chat()


if __name__ == "__main__":
    main()
