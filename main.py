import openai
from dotenv import load_dotenv
from langchain import hub
from langchain.agents import create_react_agent, AgentExecutor
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import Tool
from langchain_experimental.agents import create_csv_agent
from langchain_groq import ChatGroq
from langchain_experimental.tools import PythonREPLTool
from pyfiglet import Figlet


load_dotenv()


def main():
    figlet = Figlet(font="small")
    print(figlet.renderText("starting..."))
    instructions = """
    You are an agent desing to write and execute Python code to answer user queries.
    You have access to a Python REPL witch you can use to execute python code.
    If you need to use a library, you can import it.
    If you need to use a function, you can define it.
    If you get an error, debug your code and try again.
    Only use the output of your code to answer the user query.
    You might know the answer to the user query, but you should always use the Python REPL to verify your answer.
    If it does not seem like you can answer the user query, just say "I don't know".
    """
    base_prompt = hub.pull("langchain-ai/react-agent-template")
    #  promt = base_prompt.with_template(instructions)
    prompt = base_prompt.partial(instructions=instructions)
    tools = [PythonREPLTool()]
    # llm = ChatAnthropic(temperature=0.0, model="claude-3-5-sonnet-20241022")
    llm = ChatGroq(temperature=0.0, model="llama-3.3-70b-versatile")

    agent = create_react_agent(
        llm=llm,
        prompt=prompt,
        tools=tools,
    )
    agent_executor  = AgentExecutor(agent=agent, tools=tools, verbose=True)
    agent_executor.invoke(
       # input={"input": "What is the sum of the first 100 prime numbers?"}
        input = {"input": """Generate and save 5 QR codes that point  to  www.udemy.com
        You should save the QR codes in a folder called "qrcodes" in the current working directory.
        You  have the qrcode library available to you.
        """
                           }
    )

    csv_agent = create_csv_agent(
        llm=llm,
        path="data/episode_info.csv",
        verbose=True,
        return_intermediate_steps=True,
        allow_dangerous_code=True
    )
    # csv_agent.invoke(
    #     input="How many columns are there in a file data/episode_info.csv?"
    # )
    # csv_agent.invoke(
    #     input="In the file data/episode_info.csv, Who was the writer of the most episodes?"
    # )

    tools_for_router_agent = [
        Tool (
            name = "Python REPL agent",
            func=lambda x: agent_executor.invoke({"input": x}),
            description="""
            Useful for executing Python code to answer user queries.
            Transrom natural language queries into Python code and execute it.
            Do not accept code as input, only natural language queries.
            """,
        ),
        Tool(
            name="CSV Agent",
            func=lambda x: csv_agent.invoke({"input": x}),
            description="""
            Useful for answering questions about CSV files.
            Transfrom natural language queries into CSV queries and execute it.
            Take an input of a natural language query and return the answer after running pandas calculations.
            """,
        )
    ]
    prompt = base_prompt.partial(instructions="")
    router_agent = create_react_agent(
        llm=llm,
        prompt=prompt,
        tools=tools_for_router_agent,
    )
    router_agent_executor = AgentExecutor(agent=router_agent, tools=tools_for_router_agent, verbose=True)
    result = router_agent_executor.invoke(
        input={
            "input": """
Find out which season had the most episodes in the CSV file,
then generate a QR code that links to a webpage with information about that season.
Save the QR code in the 'qrcodes' folder.
    """
        }
    )
    # Decorate the output with color
    print("\033[92m" + "Router Agent Result:\n" + "\033[0m")
    print(result["output"])


if __name__ == "__main__":
    main();
