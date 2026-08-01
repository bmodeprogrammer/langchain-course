from dotenv import load_dotenv
load_dotenv()
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = 'qwen3:latest'

# ---- Tools 

@tool
def get_product_price(product:str) -> str:
    """
    Look up the price of a product in the catalog.
    Args:
        product (str): The name of the product.
    Returns:
        str: The price of the product.
    """
    prices = {
        "laptop": "$999.99",
        "phone": "$599.99",
        "headphones": "$199.99",
    }
    # For demonstration purposes, we return a hardcoded price.
    return prices.get(product, 0)

@tool
def apply_discount(price:float, discount_tier:str) -> float:
    """
    Apply a discount to a given price based on the discount tier.
    Args:
        price (float): The original price.
        discount_tier (str): The discount tier ('silver', 'gold', 'platinum').
    Returns:
        float: The discounted price.
    """
    discounts = {
        "silver": 0.05,
        "gold": 0.10,
        "platinum": 0.15,
    }
    discount = discounts.get(discount_tier, 0)
    return round(price * (1 - discount), 2)

# ---- Agent Loop

@traceable(name="agent_loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {tool.name: tool for tool in tools}

    llm = init_chat_model(model=MODEL, model_provider="ollama", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful assistant that can look up product prices and apply discounts.\n"
                "STRICT RULES - you must follow these rules:\n"
                "1. NEVER guess or assume any product price. You must use the get_product_price tool to look up prices.\n"
                "2. NEVER use your own knowledge or make assumptions about product prices.\n"
                "3. Only call apply_discount after you have obtained a price from get_product_price."
                "Pass the extact price retuned by get_product_price - do not pass a made-up number.\n"
                "4. Only use the discount tiers: silver, gold, platinum. Do not make up any other discount tiers.\n"
                "5. Do not apply discount using mathematical calculations or your own knowledge. You must use the apply_discount tool to apply discounts.\n"
                "6. If the user does not specify a discount tier, ask them to provide one.\n"
            )
        ),
        HumanMessage(content=question)
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        if not tool_calls:
            return ai_message.content

        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"Iteration {iteration}: Tool call detected - {tool_name} with args {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found.")

        observation = tool_to_use.invoke(tool_args)
        print(f"Observation from tool '{tool_name}': {observation}")

        messages.append(ai_message)
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
        )
    print("ERROR: Max iterations reached without a final answer.")
    return None

if __name__ == "__main__":
    print("Hello from langchain-course!")
    print()
    result = run_agent("What is the price of a laptop and apply a gold discount?")
    print(result)

