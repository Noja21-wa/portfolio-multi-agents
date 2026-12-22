"""Mini-projet 3 : analyse de portefeuille multi-agents avec LangGraph."""
import json
import os
import re
import sys
from datetime import date
from typing import Literal

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command
from pydantic import BaseModel

MEMBERS = ("read_portfolio_agent", "search_agent", "doc_writer_agent")
MAX_STEPS = 6  # garde-fou contre les boucles infinies


@tool
def read_portfolio(path: str) -> str:
    """Lit un portefeuille JSON et calcule le capital investi et les poids."""
    try:
        with open(path, encoding="utf-8") as f:
            positions = json.load(f)
        total = sum(p["quantity"] * p["purchase_price"] for p in positions)
        sectors = {}
        for p in positions:
            invested = p["quantity"] * p["purchase_price"]
            p["total_invested"] = round(invested, 2)
            p["weight_pct"] = round(100 * invested / total, 2)
            sectors[p["sector"]] = round(sectors.get(p["sector"], 0) + p["weight_pct"], 2)
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as e:
        return f"ERREUR de lecture de {path} : {e!r}"
    return json.dumps({"total_invested": round(total, 2), "sector_weights_pct": sectors,
                       "positions": positions})


@tool
def compute_performance(positions: list[dict]) -> str:
    """Calcule les gains/pertes. Chaque élément : symbol, quantity,
    purchase_price, current_price (prix trouvé par la recherche)."""
    rows, cost_sum, value_sum = [], 0.0, 0.0
    for p in positions:
        cost = float(p["quantity"]) * float(p["purchase_price"])
        value = float(p["quantity"]) * float(p["current_price"])
        cost_sum += cost
        value_sum += value
        rows.append({"symbol": p["symbol"], "value": round(value, 2),
                     "gain": round(value - cost, 2),
                     "return_pct": round(100 * (value / cost - 1), 2)})
    return json.dumps({"positions": rows, "covered_cost": round(cost_sum, 2),
                       "covered_value": round(value_sum, 2),
                       "return_pct": round(100 * (value_sum / cost_sum - 1), 2) if cost_sum else None})


class Route(BaseModel):
    next: Literal["read_portfolio_agent", "search_agent", "doc_writer_agent", "FINISH"]
    instruction: str  # consigne pour l'agent choisi, ou réponse finale si FINISH


SUPERVISOR = """Tu es team_supervisor. Tu diriges :
- read_portfolio_agent : lit un portefeuille JSON depuis un chemin ;
- search_agent : cherche des informations sur le web ;
- doc_writer_agent : rédige le rapport détaillé.
Choisis uniquement les agents nécessaires à la demande. Pour un rapport complet :
lecture, puis recherche, puis rédaction. Une question simple n'exige pas de rapport.
Quand la demande est satisfaite, réponds FINISH et mets dans instruction la réponse
destinée à l'utilisateur (vide si le rapport vient d'être rédigé)."""

PROMPTS = {
    "read_portfolio_agent": "Lis le portefeuille avec ton outil et restitue TOUTES les "
    "données fidèlement. N'invente rien. Réponds en quelques lignes compactes. Signale les erreurs ou valeurs suspectes. Ne rédige ni rapport "
    "ni recommandations : d'autres agents s'en chargent.",
    "search_agent": "Utilise Tavily pour trouver le cours récent de chaque symbole et les "
    "tendances des secteurs concernés. Donne pour chaque fait sa date et son URL. "
    "Ne rédige ni rapport ni recommandations. Si une information est introuvable, dis-le. Cherche chaque symbole séparément (ex. : XOM stock price), sans pages d'options. "
    "Fais au maximum 6 recherches, une à la "
    "fois, et réponds de façon concise (300 mots au plus).",
    "doc_writer_agent": """Rédige un rapport détaillé en français, en Markdown, avec
exactement ces sections : Introduction on market landscape, Portfolio Overview,
Investment Strategy, Performance Analysis, Recommendations, Conclusion, References.
Utilise compute_performance pour tous les calculs de performance. N'invente ni prix
ni URL ; signale les données manquantes. Justifie chaque recommandation (rendement ou
risque) et précise qu'il ne s'agit pas d'un conseil financier.
Règles :
- Garde les titres de sections exactement en anglais, comme ci-dessus.
- Les montants sont en dollars US ($), jamais en euros.
- La stratégie n'est pas fournie : présente-la comme une déduction tirée des positions.
  Des actions uniquement américaines ne sont pas une diversification géographique.
- Calcule les durées de détention à partir des dates d'achat, sinon n'en donne pas.
- N'écris un chiffre de marché que s'il figure dans les résultats de recherche, avec
  l'URL d'où il vient. N'affirme pas que les données ont été vérifiées. Aucune comparaison à un indice ni
  contexte macroéconomique sans source dans les résultats.""",
}


def compact_search(search_tool):
    """Raccourcit les résultats Tavily pour respecter la limite de tokens."""
    @tool
    def web_search(query: str) -> str:
        """Recherche sur le web. Retourne titre, URL et court extrait."""
        results = search_tool.invoke({"query": query}).get("results", [])
        return json.dumps([{"title": r["title"], "url": r["url"], "content": r["content"][:400]}
                           for r in results], ensure_ascii=False) or "Aucun résultat."
    return web_search


def build_graph(llm, search_tool):
    tools = {"read_portfolio_agent": [read_portfolio], "search_agent": [compact_search(search_tool)],
             "doc_writer_agent": [compute_performance]}
    limits = {"search_agent": [ToolCallLimitMiddleware(run_limit=6)]}
    agents = {name: create_agent(llm, tools[name], system_prompt=PROMPTS[name],
                                 middleware=limits.get(name, [])) for name in MEMBERS}
    router = llm.with_structured_output(Route, method="json_schema")

    class State(MessagesState):
        task: str
        steps: int

    def supervisor(state: State) -> Command[Literal[*MEMBERS, "__end__"]]:
        if state.get("steps", 0) >= MAX_STEPS:
            return Command(goto=END)
        done = [m.name for m in state["messages"] if m.name in MEMBERS]
        # Rapport demandé : ordre fixé par le code, sans dépendre du modèle.
        query = state["messages"][0].content.lower()
        if "rapport" in query or "report" in query:
            pending = [n for n in MEMBERS if n not in done]
            if not pending:
                return Command(goto=END)
            return Command(goto=pending[0], update={
                "task": "Exécute ton rôle pour le rapport demandé.",
                "steps": state.get("steps", 0) + 1})
        # Autres demandes : le modèle choisit, en voyant qui a déjà répondu.
        history = [HumanMessage(f"[Résultat de {m.name}]\n{m.content}") if m.name in MEMBERS else m
                   for m in state["messages"]]
        note = f"\nAgents ayant déjà répondu, à ne pas rappeler : {', '.join(done) or 'aucun'}."
        route = router.invoke([SystemMessage(SUPERVISOR + note)] + history)
        if route.next in done:
            return Command(goto=END)
        if route.next == "FINISH":
            update = {"messages": [HumanMessage(route.instruction, name="supervisor")]} \
                if route.instruction.strip() else {}
            return Command(goto=END, update=update)
        return Command(goto=route.next, update={"task": route.instruction,
                                                "steps": state.get("steps", 0) + 1})

    def worker(name):
        def node(state: State) -> Command[Literal["supervisor"]]:
            order = HumanMessage(f"Date : {date.today()}. Ta tâche : {state['task']}")
            result = agents[name].invoke({"messages": state["messages"] + [order]})
            text = result["messages"][-1].text
            if name == "read_portfolio_agent":  # données complètes, sans résumé du LLM
                raw = "\n".join(str(m.content) for m in result["messages"] if m.type == "tool")
                text += "\n\nDonnées brutes (montants en USD, $) :\n" + raw
            if name == "search_agent":  # conserver les vraies URL pour les références
                raw = " ".join(str(m.content) for m in result["messages"] if m.type == "tool")
                urls = dict.fromkeys(re.findall(r'https?://[^\s"\'<>\\]+', raw))
                text += "\n\nSources consultées :\n" + "\n".join(list(urls)[:10])
            answer = HumanMessage(text, name=name)
            return Command(goto="supervisor", update={"messages": [answer]})
        return node

    graph = StateGraph(State)
    graph.add_node("supervisor", supervisor)
    for name in MEMBERS:
        graph.add_node(name, worker(name))
    graph.add_edge(START, "supervisor")
    return graph.compile()


def main():
    load_dotenv()
    query = " ".join(sys.argv[1:]) or "Analyse portfolio.json et génère un rapport complet."
    llm = init_chat_model(os.getenv("MODEL", "groq:openai/gpt-oss-120b"), temperature=0, max_retries=10)
    graph = build_graph(llm, TavilySearch(max_results=2))
    last = None
    for update in graph.stream({"messages": [HumanMessage(query)]}, stream_mode="updates"):
        for node, data in update.items():
            print(f"--> {node}")
            for msg in (data or {}).get("messages", []):
                last = msg
                if msg.name == "doc_writer_agent":
                    with open("rapport.md", "w", encoding="utf-8") as f:
                        f.write(msg.content.replace("€", "$"))
                    print("Rapport enregistré dans rapport.md")
    if last and last.name != "doc_writer_agent":
        print("\n" + last.content)


if __name__ == "__main__":
    main()