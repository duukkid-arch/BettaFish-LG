"""CLI entry point."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import click
from rich.console import Console
from rich.panel import Panel

from graph.main_graph import build_graph, initial_state
from tools import usage

console = Console()


@click.command()
@click.argument("topic")
@click.option("--session", default="default", help="Session ID for memory.")
@click.option("--checkpoint", default=None, help="Checkpoint DB path (default: $CHECKPOINT_DB).")
def main(topic: str, session: str, checkpoint: str):
    """Run sentiment analysis on a topic."""
    console.print(Panel.fit(
        f"[bold cyan]BettaFish-LG v0.2[/]\nTopic: {topic}",
        border_style="cyan",
    ))

    graph = build_graph(checkpoint)
    config = {"configurable": {"thread_id": session}, "recursion_limit": 30}

    final_report = None
    for event in graph.stream(initial_state(topic, session), config=config):
        for node_name, payload in event.items():
            console.print(f"\n[bold yellow]→ {node_name}[/]")
            if payload.get("host_directive"):
                console.print(f"  [dim cyan]directive:[/] {payload['host_directive']}")
            if payload.get("stability_hint"):
                console.print(f"  [dim magenta]reliability:[/] {payload['stability_hint']}")
            conv = payload.get("convergence")
            if conv and conv.get("last_gain") is not None:
                console.print(
                    f"  [dim]convergence:[/] gain={conv['last_gain']:.2f} "
                    f"stop={conv['stop']} ({conv['reason']})"
                )
            for r in payload.get("agent_results", []):
                console.print(f"  [bold]{r['agent_name']}[/]:")
                console.print(f"    {r['content']}")
                if r.get("sources"):
                    console.print(f"    [dim]sources: {len(r['sources'])} URLs[/]")
                console.print(f"    [dim]confidence: {r.get('confidence', '?')}[/]")
            if payload.get("next_speaker"):
                console.print(f"  [dim]→ next:[/] {payload['next_speaker']}")
            if payload.get("final_report"):
                final_report = payload["final_report"]

    # Totals come from the meter, not from re-adding the per-node deltas the
    # graph already accumulated into state.
    console.print(f"\n[bold green]✓ Done.[/]\n{usage.render_summary()}")
    if final_report:
        console.print(Panel.fit(
            "[bold green]Report generated.[/]\n"
            "Check the [cyan]reports/[/] folder for the Markdown file.",
            border_style="green",
        ))


if __name__ == "__main__":
    main()
