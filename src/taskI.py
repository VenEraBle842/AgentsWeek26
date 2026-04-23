from src.template import *

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TASK 1. Tool-Calling Agent (ReAct loop)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# 1.1. Define SHOP_TOOLS_SCHEMA — tool descriptions for the LLM.
#
# Below are stub functions with signatures but no descriptions.
# The LLM needs to understand what each tool does and what its parameters mean.
#
# Task: add a docstring (description + Args) to each function.
# The convert_to_openai_tool() function from the template will generate the JSON schema automatically.
# For docstring format details, see Google-style docstrings.

def search_products(
    query: str = "",
    category: str | None = None,
    brand: str | None = None,
    max_price: float | None = None,
    sort_by: str | None = None,
) -> list:
    """
    Searches the product catalog based on given criteria.

    Args:
        query: Free-text search query targeting name, category, brand, or tags.
        category: Exact product category (e.g., 'headphones', 'mouse').
        brand: Exact brand name (e.g., 'Sony', 'Logitech').
        max_price: The maximum allowable price.
        sort_by: Field to sort results by ('price_asc' or 'rating_desc').
    """
    ...

def add_to_cart(product_id: str, quantity: int = 1) -> dict:
    """
    Adds a specific product to the user's shopping cart.

    Args:
        product_id: The unique identifier for the product (e.g., 'p1').
        quantity: The number of items to add. Defaults to 1.
    """
    ...

SHOP_TOOLS_SCHEMA = [
    convert_to_openai_tool(search_products),
    convert_to_openai_tool(add_to_cart),
]


# 1.2. Implement run_shopping_agent — a ReAct shop agent.
def run_shopping_agent(user_message: str, state: ShopState, tools: ShopTools, tracer: ToolTracer) -> str:
    """
    ReAct shop agent. Receives a user message and iteratively:
      1. Calls the LLM with the history and tool schema.
      2. If the LLM returns tool_calls — executes each tool:
           search_products -> saves result to state.last_results, records in tracer
           add_to_cart     -> adds product to state.cart, records in tracer
         Adds a ToolMessage with the result to the history and repeats the loop.
      3. If tool_calls is empty — returns the text response from the LLM.
    """
    messages = [
        SystemMessage(
            content="You are a helpful shopping assistant. Use available tools to search the catalog and add items to the cart."),
        HumanMessage(content=user_message)
    ]

    while True:
        response = llm_chat(messages, tools=SHOP_TOOLS_SCHEMA)
        messages.append(response)

        if not response.tool_calls:
            return response.content

        for call in response.tool_calls:
            name = call["name"]
            args = call["args"]
            result = None

            if name == "search_products":
                result = tools.search_products(**args)
                state.last_results = result
            elif name == "add_to_cart":
                result = tools.add_to_cart(state, **args)

            tracer.record(name, args, result)
            messages.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"]))
