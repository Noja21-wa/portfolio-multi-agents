# Mini-projet 3 : portefeuille multi-agents (LangGraph)

## Lancer (Python 3.11+)
    pip install -r requirements.txt
    cp .env.example .env      # puis mettre vos clés (console.groq.com, tavily.com)
    python app.py
    python app.py "Quels secteurs contient portfolio.json ?"

## Architecture
    START -> team_supervisor <-> read_portfolio_agent
                             <-> search_agent (Tavily)
                             <-> doc_writer_agent
             team_supervisor -> END

- Communication : historique de messages partagé ; chaque réponse porte le nom de l'agent.
- Coordination : seul le superviseur route, les agents lui rendent toujours la main.
- Décision : sortie structurée (agent suivant + consigne), limite de 6 délégations.
- Fiabilité : les poids et rendements sont calculés en Python, pas par le LLM.
- Intérêt : rôles séparés, faciles à tester et à étendre.

## Limites
Les cours viennent de recherches web : ils peuvent être datés ou faux, à vérifier.
Dividendes, frais et divisions d'actions sont ignorés. Ce n'est pas un conseil financier.
portfolio.json contient des données d'exemple fictives.

## Routage
Si la demande contient « rapport » ou « report », le code impose l'ordre
lecture, recherche, rédaction. Sinon, le LLM choisit les agents.

## Exemples de sortie
- `rapport.md` : sortie brute de l'application, qui peut contenir des erreurs.
- `rapport_final.md` : version vérifiée et corrigée après génération.