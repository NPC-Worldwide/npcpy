"""
Example: Connect an NPC to Floo's remote MCP server.

Floo (https://getfloo.com) runs agents' web apps in production: hosting,
Postgres, sign-in for people and agents, scheduled jobs, file storage,
secrets, and logs. Its MCP server is live and remote at
https://api.getfloo.com/mcp (Streamable HTTP transport), so an NPC team
can create, deploy, and inspect production apps through Floo's tools
(list_orgs, list_apps, create_app, plan_deploy, list_deploys, get_logs,
set_env_var, and more) without running anything locally.

Setup:
    export FLOO_KEY="your Floo API key"   # or use OAuth with your Floo account
    pip install npcpy

Docs: https://getfloo.com/docs/guides/mcp
"""

import os

from npcpy.npc_compiler import ToolAgent

# A remote MCP server spec is a dict with a "url", a "transport", and
# optional "headers". npcpy's MCPClientNPC (npcpy/serve.py) passes the
# headers to the Streamable HTTP client, so the Floo API key travels as a
# Bearer token. Never hard-code the key; read it from the environment.
FLOO_MCP_SERVER = {
    "name": "floo",
    "url": "https://api.getfloo.com/mcp",
    "transport": "streamable-http",
    "headers": {"Authorization": f"Bearer {os.environ.get('FLOO_KEY', '')}"},
}


def main():
    if not os.environ.get("FLOO_KEY"):
        raise SystemExit("Set FLOO_KEY to your Floo API key before running this example.")

    # ToolAgent forwards mcp_servers to the agent; the same spec dict can
    # also be listed under `mcp_servers:` in a team's team.ctx file or in
    # an .npc file (see docs/guides/building-applications.md).
    deployer = ToolAgent(
        name="floo_deployer",
        primary_directive=(
            "You are a deployment specialist. Use the Floo MCP tools to "
            "create and deploy production web apps, check deploy status, "
            "and read logs when something fails."
        ),
        model="muse-glimmer",
        provider="ollama",
        mcp_servers=[FLOO_MCP_SERVER],
    )

    result = deployer.check_llm_command(
        "List my Floo orgs and apps, then tell me which apps have a "
        "failed deploy in their most recent deploys."
    )
    print(result)


if __name__ == "__main__":
    main()
