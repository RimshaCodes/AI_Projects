import dotenv
import os
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain.agents import create_agent
# from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
import uuid
from langchain.agents.middleware import SummarizationMiddleware

dotenv.load_dotenv()


class Agent:
    def __init__(self, checkpointer):
        self.llm = ChatGroq(
            model='openai/gpt-oss-20b',
            temperature=0.5,
        )

        self.agent = create_agent(
            model=self.llm,
            system_prompt='Give short answers',
            # checkpointer=InMemorySaver()
            checkpointer=checkpointer,
            middleware=[SummarizationMiddleware(
                model=self.llm,
                trigger=("tokens", 100),
                keep=("messages", 4)
            )]
        )

    def chat_loop(self):
        active_Session = 'session_4'
        while True:
            user_input = input(
                f"({active_Session}) Ask something: (type 'q' to terminate or type 'ch' to change sessions):").strip().lower()

            if user_input == 'q':
                print("Good luck")
                break

            if user_input == 'ch':
                active_Session = 'session_2' if active_Session == 'session_1' else 'session_1'
                print('Done')
                continue

            config = {
                'configurable': {
                    'thread_id': active_Session

                }
            }

            response = self.agent.invoke({
                "messages": [HumanMessage(content=user_input)],
            }, config=config)

            print(response['messages'][-1].content)

        config_history = {
            'configurable': {
                'thread_id': 'session_4'

            }
        }

        state = self.agent.get_state(config_history)
        print(state.values.get('messages', []))


def main():

    db_url = os.environ["DATABASE_URL"]

    # you only need to run this once
    with PostgresSaver.from_conn_string(db_url) as checkpointer:
        checkpointer.setup()

        agent = Agent(checkpointer)
        agent.chat_loop()


if __name__ == "__main__":
    main()
