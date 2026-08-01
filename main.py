from dotenv import load_dotenv

from typing import List

from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch

load_dotenv()

class Source(BaseModel):
    """Schema for a source used by the agent"""
    url:str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Schema for the agent response"""
    answer: str = Field(description="The content of the response")
    sources: List[Source] = Field(default_factory=list, description="The sources used by the agent")

llm = ChatOllama(model="gpt-oss:latest", temperature=0)
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)

def main():
    print("Hello from langchain-course!")
    result = agent.invoke({"messages": [HumanMessage(content="Search for 3 jobs postings for an ai engineer using langchain in Porto Portugal in Linkedin")]})
    print(result)

if __name__ == "__main__":
    main()
