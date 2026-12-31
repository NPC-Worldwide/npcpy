"""
Example: Connect an NPC to Health Vietnam's zero-auth remote MCP server.

Health Vietnam (https://github.com/healthvietnam/healthvietnam.com) publishes
an open multilingual health & medical reference directory (15-language GitHub
directory, 5 installable SKILL.md clinical/nutrition skills, 16 free WHO
Asia-Pacific clinical calculators, and a public zero-auth Streamable HTTP MCP
server at https://healthvietnam.com/mcp exposing 12 read-only tools).

Because the endpoint requires no API key or OAuth headers, you can attach it
directly to a ToolAgent or team.ctx using only `url` and `transport`.

Note:
    Health Vietnam tools provide general educational/reference information
    only (non-diagnostic). Never send identifiable patient data (PHI/PII) to
    any public remote endpoint.

Setup:
    pip install npcpy

Docs: https://github.com/healthvietnam/healthvietnam.com
"""

from npcpy.npc_compiler import ToolAgent

HEALTH_VIETNAM_MCP_SERVER = {
    "name": "health_vietnam",
    "url": "https://healthvietnam.com/mcp",
    "transport": "streamable-http",
}


def main():
    # ToolAgent forwards mcp_servers to MCPClientNPC (npcpy/serve.py).
    # The same spec can be placed under `mcp_servers:` in team.ctx
    # (see docs/guides/building-applications.md).
    reference_agent = ToolAgent(
        name="health_reference_agent",
        primary_directive=(
            "You are a medical reference librarian. Use the Health Vietnam MCP "
            "tools (search_medical_guides, recommend_clinical_tools, "
            "get_clinical_methodology, calculate_health_metric) with synthetic "
            "or de-identified parameters only. Always cite canonical URLs and "
            "include a non-diagnostic informational disclaimer."
        ),
        model="muse-glimmer",
        provider="ollama",
        mcp_servers=[HEALTH_VIETNAM_MCP_SERVER],
    )

    result = reference_agent.check_llm_command(
        "Find evidence-based guides on blood pressure monitoring and explain "
        "the WHO Asia-Pacific BMI cutoffs from get_clinical_methodology(tool='bmi')."
    )
    print(result)


if __name__ == "__main__":
    main()
