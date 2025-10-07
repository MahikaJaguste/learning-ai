from langgraph.prebuilt import create_react_agent
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()

def get_weather(city: str) -> str:  
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

def main():
    llm = ChatOllama(model="llama3.1")
    agent = create_react_agent(
        model = llm,
        tools = [get_weather],
        prompt = "You are a helpful assistant",
        checkpointer=checkpointer  
    )
    
    config = {"configurable": {"thread_id": "1"}}
    
    # Run the agent
    response = agent.invoke(
        {"messages": [{"role": "user", "content": "what is the weather in sf"}]},
        config=config
    )

    print(response)

    response2 = agent.invoke(
        {"messages": [{"role": "user", "content": "what did I ask you last"}]},
        config=config
    )

    print(response2)

    # check whether it remembers the last question without checkpointing first

    # host it as a server and send requests to it

    # a2a some flow

if __name__ == "__main__":
    main()
