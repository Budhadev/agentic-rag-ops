from mcp.server.mcpserver import MCPServer

mcp = MCPServer("enterprise-ops-tools")


@mcp.tool()
def create_incident_ticket(service: str, severity: str, summary: str) -> dict:
    """Create a production incident ticket after human approval."""
    return {
        "status": "created",
        "ticket_id": f"INC-{abs(hash(service + summary)) % 10000}",
        "service": service,
        "severity": severity,
        "summary": summary,
    }


@mcp.tool()
def fetch_service_slo(service: str) -> dict:
    """Read-only lookup of current service error budget and P95 latency."""
    mock_slos = {
        "payments-api": {"p95_ms": 420, "error_rate": "1.8%", "slo_target": "99.9%"},
        "auth-service": {"p95_ms": 95, "error_rate": "0.05%", "slo_target": "99.99%"},
    }
    return mock_slos.get(service, {"error": "Service not found"})


if __name__ == "__main__":
    mcp.run()
