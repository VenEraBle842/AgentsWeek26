from src.template import *
from src.taskI import SHOP_TOOLS_SCHEMA

from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TASK 2. Memory Agent
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

PROFILE_PATH = Path("user_profile.json")
# Recommended profile fields:
#   name       — user name
#   brand      — preferred brand
#   max_price  — maximum price
#   color      — preferred color
#   category   — category of interest

def load_profile(path: Path = PROFILE_PATH) -> dict:
    """Loads profile from JSON. Returns {} if file does not exist."""
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_profile(profile: dict, path: Path = PROFILE_PATH) -> None:
    """Saves the profile dict to a file as JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, ensure_ascii=False)

def update_profile(key: str, value: str) -> dict:
    """
    Updates or saves a user preference to their profile.

    Args:
        key: The profile field to update (e.g., 'name', 'brand', 'max_price', 'color', 'category').
        value: The value to set for the preference.
    """
    ...

SHOP_TOOLS_SCHEMA_WITH_MEMORY = SHOP_TOOLS_SCHEMA + [
    convert_to_openai_tool(update_profile)
]

def run_memory_agent(
    user_message: str,
    state: ShopState,
    tools: ShopTools,
    tracer: ToolTracer,
    history: list,
    profile_path: Path = PROFILE_PATH,
) -> tuple:
    """
    Memory agent. Extends run_shopping_agent with long-term and short-term memory.

    Long-term memory:
      - Loads profile from file (load_profile) on each run
      - Passes profile to agent via SystemMessage
      - update_profile tool updates the profile on disk when preferences are first mentioned

    Short-term memory:
      - history contains the full message history from previous turns (including ToolMessages)
      - This allows the agent to "see" the results of past searches in the next turn
      - Added to the query before calling the LLM

    Returns (response: str, updated_history: list).
    Hint: save ALL messages to history (HumanMessage, AIMessage, ToolMessage),
    so the agent knows what was found in the next turn.
    """
    profile = load_profile(profile_path)
    sys_prompt = f"You are a helpful shopping assistant. User Profile: {json.dumps(profile)}"
    sys_msg = SystemMessage(content=sys_prompt)

    # Ensure system message is always up-to-date at the start of history
    if not history:
        history.append(sys_msg)
    elif isinstance(history[0], SystemMessage):
        history[0] = sys_msg
    else:
        history.insert(0, sys_msg)

    history.append(HumanMessage(content=user_message))

    while True:
        response = llm_chat(history, tools=SHOP_TOOLS_SCHEMA_WITH_MEMORY)
        history.append(response)

        if not response.tool_calls:
            return response.content, history

        for call in response.tool_calls:
            name = call["name"]
            args = call["args"]
            result = None

            if name == "search_products":
                result = tools.search_products(**args)
                state.last_results = result
            elif name == "add_to_cart":
                result = tools.add_to_cart(state, **args)
            elif name == "update_profile":
                profile[args["key"]] = args["value"]
                save_profile(profile, profile_path)
                result = {"ok": True, "profile": profile}

            tracer.record(name, args, result)
            history.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"]))
