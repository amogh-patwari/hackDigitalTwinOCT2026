"""3D Spatial Digital Twin & 2D Architectural Layout Visualizer.

Renders interactive 3D room geometries and high-contrast spatial telemetry using Plotly.
Designed for minimalist aesthetics with full Light Mode & Dark Mode compatibility.
"""
from typing import Any, Dict, List, Optional
import plotly.graph_objects as go

# High-contrast, theme-agnostic minimalist color palette
PALETTE = {
    "person": "#10b981",          # Emerald Green
    "seat_occupied": "#059669",   # Deep Jade
    "seat_vacant": "#94a3b8",     # Slate Gray
    "light_on": "#f59e0b",        # Amber Gold
    "light_off": "#475569",       # Charcoal Slate
    "fan_on": "#06b6d4",          # Cyan Breeze
    "fan_off": "#475569",         # Muted Slate
    "ac_on": "#0284c7",           # Sky Cool Blue
    "ac_off": "#475569",          # Muted Slate
    "electronics": "#8b5cf6",     # Electric Violet
    "wireframe": "#64748b",       # Steel Slate
    "floor": "rgba(100, 116, 139, 0.08)",
}

SYMBOLS_3D = {
    "person": "circle",
    "seat": "square",
    "light": "diamond",
    "fan": "cross",
    "ac": "square",
    "computer": "circle",
    "screen": "diamond",
    "other": "circle",
}


def build_3d_twin(
    objects: List[Dict[str, Any]],
    room_w: float = 10.0,
    room_l: float = 8.0,
    room_h: float = 3.0,
) -> go.Figure:
    """Builds an interactive 3D spatial twin representation of the room."""
    fig = go.Figure()

    # 1. Room Boundary Wireframe (Corner columns, floor perimeter, ceiling perimeter)
    # Floor rectangle
    fx = [0, room_w, room_w, 0, 0]
    fy = [0, 0, room_l, room_l, 0]
    fz = [0, 0, 0, 0, 0]

    # Ceiling rectangle
    cx = [0, room_w, room_w, 0, 0]
    cy = [0, 0, room_l, room_l, 0]
    cz = [room_h, room_h, room_h, room_h, room_h]

    # Floor perimeter
    fig.add_trace(go.Scatter3d(
        x=fx, y=fy, z=fz, mode="lines",
        line=dict(color=PALETTE["wireframe"], width=3),
        name="Floor Boundary", hoverinfo="none", showlegend=False,
    ))

    # Ceiling perimeter
    fig.add_trace(go.Scatter3d(
        x=cx, y=cy, z=cz, mode="lines",
        line=dict(color=PALETTE["wireframe"], width=2, dash="dash"),
        name="Ceiling Boundary", hoverinfo="none", showlegend=False,
    ))

    # 4 Vertical corner pillars
    for px, py in [(0, 0), (room_w, 0), (room_w, room_l), (0, room_l)]:
        fig.add_trace(go.Scatter3d(
            x=[px, px], y=[py, py], z=[0, room_h], mode="lines",
            line=dict(color=PALETTE["wireframe"], width=2),
            hoverinfo="none", showlegend=False,
        ))

    # Semi-transparent floor polygon
    fig.add_trace(go.Mesh3d(
        x=[0, room_w, room_w, 0],
        y=[0, 0, room_l, room_l],
        z=[0, 0, 0, 0],
        i=[0, 0], j=[1, 2], k=[2, 3],
        color=PALETTE["floor"], opacity=0.35,
        hoverinfo="none", showlegend=False,
    ))

    # Group detected objects by category & state for clear 3D markers
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for o in objects:
        cat = o.get("category", o.get("type", "other"))
        state = o.get("state", "unknown")
        key = f"{cat}_{state}"
        groups.setdefault(key, []).append(o)

    for group_key, items in groups.items():
        cat = items[0].get("category", items[0].get("type", "other"))
        state = items[0].get("state", "unknown")

        xs, ys, zs, texts, customdata = [], [], [], [], []
        color = PALETTE["electronics"]
        sym = SYMBOLS_3D.get(cat, "circle")
        size = 8

        if cat == "person":
            color = PALETTE["person"]
            sym = "circle"
            size = 11
            default_z = 0.85
        elif cat in ("seat", "chair", "sofa", "bench"):
            color = PALETTE["seat_occupied"] if state == "occupied" else PALETTE["seat_vacant"]
            sym = "square"
            size = 9
            default_z = 0.45
        elif cat in ("light", "ceiling light"):
            color = PALETTE["light_on"] if state == "on" else PALETTE["light_off"]
            sym = "diamond"
            size = 10
            default_z = room_h - 0.15
        elif "fan" in cat:
            color = PALETTE["fan_on"] if state == "on" else PALETTE["fan_off"]
            sym = "cross"
            size = 10
            default_z = room_h - 0.35
        elif cat in ("ac", "air conditioner"):
            color = PALETTE["ac_on"] if state == "on" else PALETTE["ac_off"]
            sym = "square"
            size = 11
            default_z = 2.3
        else:
            default_z = 0.75

        label_name = f"{cat.upper()} ({state.upper()})"

        for item in items:
            raw_x = item.get("x", 0.5)
            raw_y = item.get("y", 0.5)
            # Map normalized [0, 1] coords to room dimensions [meters]
            x_m = round(raw_x * room_w, 2)
            y_m = round(raw_y * room_l, 2)
            z_m = round(item.get("z", default_z), 2)

            conf = item.get("confidence", 0.9)
            t_name = item.get("type", cat)

            xs.append(x_m)
            ys.append(y_m)
            zs.append(z_m)
            texts.append(f"<b>{t_name.upper()}</b><br>State: {state}<br>Conf: {conf:.2f}<br>Loc: ({x_m}m, {y_m}m, {z_m}m)")
            customdata.append([cat, state, conf])

        fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs, mode="markers",
            name=label_name,
            marker=dict(
                symbol=sym, size=size, color=color,
                line=dict(color="#ffffff", width=1),
                opacity=0.92,
            ),
            text=texts,
            hoverinfo="text",
        ))

    # Configure 3D scene camera & styling for seamless dark/light mode
    fig.update_layout(
        height=520,
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5,
            font=dict(size=11),
        ),
        scene=dict(
            xaxis=dict(
                title="Width (m)", range=[-0.5, room_w + 0.5],
                backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(128,128,128,0.18)",
                showbackground=False, zerolinecolor="rgba(128,128,128,0.3)",
            ),
            yaxis=dict(
                title="Length (m)", range=[-0.5, room_l + 0.5],
                backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(128,128,128,0.18)",
                showbackground=False, zerolinecolor="rgba(128,128,128,0.3)",
            ),
            zaxis=dict(
                title="Height (m)", range=[-0.1, room_h + 0.5],
                backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(128,128,128,0.18)",
                showbackground=False, zerolinecolor="rgba(128,128,128,0.3)",
            ),
            aspectratio=dict(x=1.2, y=1.0, z=0.45),
            camera=dict(
                eye=dict(x=1.45, y=-1.55, z=1.15),
                center=dict(x=0, y=0, z=-0.1),
            ),
        ),
    )
    return fig


def build_2d_floor_plan(objects: List[Dict[str, Any]]) -> go.Figure:
    """Builds a crisp 2D architectural top-down floor plan view."""
    fig = go.Figure()

    # Room border
    fig.add_shape(
        type="rect", x0=0, y0=0, x1=1, y1=1,
        line=dict(color="#64748b", width=2),
        fillcolor="rgba(100, 116, 139, 0.05)",
    )

    groups: Dict[str, List[Dict[str, Any]]] = {}
    for o in objects:
        cat = o.get("category", o.get("type", "other"))
        state = o.get("state", "unknown")
        groups.setdefault((cat, state), []).append(o)

    for (cat, state), items in groups.items():
        if cat == "person":
            color, fill, name = PALETTE["person"], PALETTE["person"], "Occupant"
            sym = "circle"
        elif "light" in cat:
            color = PALETTE["light_on"] if state == "on" else PALETTE["light_off"]
            fill = color
            name = f"Lighting ({state})"
            sym = "diamond"
        elif "fan" in cat:
            color = PALETTE["fan_on"] if state == "on" else PALETTE["fan_off"]
            fill = color
            name = f"Ventilation ({state})"
            sym = "cross"
        elif cat in ("ac", "air conditioner"):
            color = PALETTE["ac_on"] if state == "on" else PALETTE["ac_off"]
            fill = color
            name = f"HVAC ({state})"
            sym = "square"
        elif cat in ("seat", "chair", "sofa"):
            color = PALETTE["seat_occupied"] if state == "occupied" else PALETTE["seat_vacant"]
            fill = color
            name = f"Seat ({state})"
            sym = "square"
        else:
            color, fill = PALETTE["electronics"], PALETTE["electronics"]
            name = f"{cat} ({state})"
            sym = "circle"

        fig.add_trace(go.Scatter(
            x=[i.get("x", 0.5) for i in items],
            y=[i.get("y", 0.5) for i in items],
            mode="markers", name=name,
            marker=dict(symbol=sym, size=15, color=fill, line=dict(color=color, width=2)),
            text=[f"<b>{i.get('type', cat).upper()}</b><br>State: {i.get('state')}<br>Confidence: {i.get('confidence', 0.9):.2f}" for i in items],
            hoverinfo="text",
        ))

    fig.update_layout(
        height=480,
        margin=dict(l=15, r=15, t=25, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[-0.05, 1.05], showgrid=False, zeroline=False, title="Room Width (Normalized 0 - 1)"),
        yaxis=dict(range=[1.05, -0.05], showgrid=False, zeroline=False, title="Room Depth (Normalized 0 - 1)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )
    return fig
