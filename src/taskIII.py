from src.template import *
from src.taskI import SHOP_TOOLS_SCHEMA

from langchain_core.messages import HumanMessage, SystemMessage

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TASK 3. Multi-Agent System
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# Implement a system of four agents + an orchestrator.
# Goal — find the best product and honestly describe its pros and cons.
# Agents work in a chain via a shared AgentContext object (defined in the template).
#
# RetrieverAgent (LLM + tools)
#   Searches for up to 5 relevant products via search_products.
#   Fills ctx.candidates and ctx.max_price.
#   Important: only pass the search tool (not add_to_cart).
#
# ProsAgent (LLM, no tools)
#   For each product in ctx.candidates, writes 1-2 sentences of pros.
#   Fills ctx.pros (dict: product_id -> pros string).
#   Records an "analyze_pros" call in tracer.
#
# ConsAgent (LLM, no tools)
#   For each product in ctx.candidates, writes 1-2 sentences of cons.
#   Fills ctx.cons (dict: product_id -> cons string).
#   Records an "analyze_cons" call in tracer.
#
# RankerAgent (no LLM — logic only)
#   Picks the best product from ctx.candidates:
#     - Filters by ctx.max_price (if set)
#     - Among remaining: highest rating; if tied — lowest price
#   Records a "rank_candidates" call in tracer. Fills ctx.best.
#
# CoordinatorAgent (orchestrator)
#   Runs agents in a chain, maintains a trace list.
#   Trace keys: "delegate_retriever", "delegate_pros", "delegate_cons",
#               "delegate_ranker", "delegate_cart".
#   No CartAgent needed — if the user asks to add to cart,
#   CoordinatorAgent does it itself via tools.add_to_cart after ranking.
#   Returns AgentResult with response, trace, and context.
#   The response should include: product name, price, rating, pros and cons.

@dataclass
class AgentResult:
    response: str
    trace: list
    context: AgentContext


class RetrieverAgent:
    def run(self, ctx: AgentContext, state: ShopState, tools: ShopTools, tracer: ToolTracer) -> AgentContext:
        """Searches for products via LLM+tools. Fills ctx.candidates and ctx.max_price."""
        messages = [
            SystemMessage(
                content="You are a search agent. You MUST use the 'search_products' tool to find up to 5 candidates based on the user's query. If the user mentions a budget or max price, explicitly pass it to the tool's 'max_price' parameter."),
            HumanMessage(content=ctx.query)
        ]

        search_schema = [t for t in SHOP_TOOLS_SCHEMA if t["function"]["name"] == "search_products"]

        response = llm_chat(messages, tools=search_schema)

        for call in response.tool_calls:
            if call["name"] == "search_products":
                args = call["args"]

                if "max_price" in args and args["max_price"] is not None:
                    ctx.max_price = float(args["max_price"])

                result = tools.search_products(**args)
                ctx.candidates = result[:5]
                tracer.record("search_products", args, result)
                break

        return ctx


class ProsAgent:
    def run(self, ctx: AgentContext, tracer: ToolTracer) -> AgentContext:
        """Finds pros for each product via LLM. Fills ctx.pros."""
        for prod in ctx.candidates:
            prompt = f"Product details: {json.dumps(prod, ensure_ascii=False)}\nWrite 1-2 sentences highlighting the pros of this product. Focus only on positive aspects."
            msg = [
                SystemMessage(content="You are an expert product reviewer."),
                HumanMessage(content=prompt)
            ]
            resp = llm_chat(msg)
            ctx.pros[prod["id"]] = resp.content

        tracer.record("analyze_pros", {"count": len(ctx.candidates)})
        return ctx


class ConsAgent:
    def run(self, ctx: AgentContext, tracer: ToolTracer) -> AgentContext:
        """Finds cons for each product via LLM. Fills ctx.cons."""
        for prod in ctx.candidates:
            prompt = f"Product details: {json.dumps(prod, ensure_ascii=False)}\nWrite 1-2 sentences highlighting the cons or drawbacks of this product. Focus only on negative aspects."
            msg = [
                SystemMessage(content="You are an expert product reviewer."),
                HumanMessage(content=prompt)
            ]
            resp = llm_chat(msg)
            ctx.cons[prod["id"]] = resp.content

        tracer.record("analyze_cons", {"count": len(ctx.candidates)})
        return ctx


class RankerAgent:
    def run(self, ctx: AgentContext, tracer: ToolTracer) -> AgentContext:
        """Picks the best product from ctx.candidates considering ctx.max_price. Fills ctx.best."""
        valid_candidates = ctx.candidates

        if ctx.max_price is not None:
            valid_candidates = [p for p in valid_candidates if p["price"] <= ctx.max_price]

        if valid_candidates:
            valid_candidates.sort(key=lambda x: (-x["rating"], x["price"]))
            ctx.best = valid_candidates[0]

        best_id = ctx.best["id"] if ctx.best else None
        tracer.record("rank_candidates", {"candidates_count": len(valid_candidates), "best_id": best_id})
        return ctx


class CoordinatorAgent:
    def __init__(self):
        self.retriever = RetrieverAgent()
        self.pros_agent = ProsAgent()
        self.cons_agent = ConsAgent()
        self.ranker = RankerAgent()

    def run(self, user_message: str, state: ShopState, tools: ShopTools) -> AgentResult:
        """Orchestrates agents. Returns AgentResult with response, trace, and context."""
        ctx = AgentContext(query=user_message)
        tracer = ToolTracer()
        trace = []

        # 1. Retrieve
        self.retriever.run(ctx, state, tools, tracer)
        trace.append("delegate_retriever")

        if ctx.candidates:
            # 2. Pros
            self.pros_agent.run(ctx, tracer)
            trace.append("delegate_pros")

            # 3. Cons
            self.cons_agent.run(ctx, tracer)
            trace.append("delegate_cons")

            # 4. Rank
            self.ranker.run(ctx, tracer)
            trace.append("delegate_ranker")

        # 5. Handle Cart and compose response
        add_requested = any(word in user_message.lower() for word in ["cart", "add", "buy", "purchase"])

        if ctx.best:
            b = ctx.best

            if add_requested:
                ctx.cart_result = tools.add_to_cart(state, b["id"])
                tracer.record("add_to_cart", {"product_id": b["id"]}, ctx.cart_result)
                trace.append("delegate_cart")

            resp_lines = [
                f"**Recommendation:** {b['name']} (${b['price']}, {b['rating']} stars)",
                f"**Pros:** {ctx.pros.get(b['id'])}",
                f"**Cons:** {ctx.cons.get(b['id'])}"
            ]
            if add_requested:
                resp_lines.append("\n*I've successfully added this item to your cart!*")
            response = "\n".join(resp_lines)
        else:
            response = "I couldn't find any products matching your criteria."

        return AgentResult(response=response, trace=trace, context=ctx)
