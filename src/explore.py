"""Explore one person's memory map in the browser: zoom in and out, click memories and links, and run the
damage simulator with your own settings.

Run from the main folder:
    python src/explore.py                 (Calvin)
    python src/explore.py Melanie
    python src/explore.py John conv-41
then open http://127.0.0.1:8050 in a browser. Building the map takes about half a minute.

Three views:
    Healthy map           the map the model sees
    After damage          the simulator's hidden answer key (the model never sees this)
    What the carer sees   the healthy map plus the answer counts of the memories that were asked about

Built on Dash Cytoscape (Cytoscape.js inside a small Dash web page). This is a tool for us to look at
the data: it shows the hidden answer key on purpose, so nothing here is ever a model input.
"""
import os
import sys
from functools import lru_cache

import dash_cytoscape as cyto
import matplotlib
import networkx as nx
from dash import Dash, Input, Output, State, ctx, dcc, html

sys.path.insert(0, os.path.dirname(__file__))
from build_graph import EDGE_TYPES
from load_graph import load_graph
from one_person import LABEL_COLORS, LINK_COLORS, ROUTE_TYPES
from retold import add_retold
from simulate import DEFAULTS, LABELS, cue_path, simulate

STATE_COLORS = {0: "#14898B", 1: "#E8853A", 2: "#C9CED6"}  # accessible, hard to reach, lost (as on the slides)
NOT_ASKED = "#E6E8EC"
CAUSE_TEXT = {
    "none": "untouched",
    "seed": "damage started here (one of the newest memories)",
    "spread": "damage spread here from a linked memory",
    "cut_off": "weakened, and every route to a healthy memory broke",
}
LABEL_TEXT = {0: "accessible", 1: "hard to reach", 2: "lost"}

name = sys.argv[1] if len(sys.argv) > 1 else "Calvin"
conv = sys.argv[2] if len(sys.argv) > 2 else None
print("Building the memory map (about half a minute) ...")
g = add_retold(load_graph(name, conv))
pos = nx.spring_layout(g, seed=0, k=0.35)  # the same layout as one_person.py, so it matches the pictures
SESSIONS = max(g.nodes[i]["session"] for i in g)


def edge_id(a, b):
    return f"{min(a, b)}-{max(a, b)}"


@lru_cache(maxsize=64)
def run_for(seed, seeds_by, p_erase, p_spread, p_break):
    return simulate(g, seed, seeds_by=seeds_by, p_erase=p_erase, p_spread=p_spread, p_break=p_break)


def colour_healthy(i, colour_by):
    node = g.nodes[i]
    if colour_by == "route":
        return LABEL_COLORS.get(node["label"], "#9AA0A6")
    if colour_by == "story":
        if node["group"] is None:
            return NOT_ASKED
        return matplotlib.colors.to_hex(matplotlib.colormaps["tab10"](node["group"] % 10))
    return matplotlib.colors.to_hex(matplotlib.colormaps["viridis"]((node["session"] - 1) / max(SESSIONS - 1, 1)))


def elements(view, colour_by, link_types, run):
    out = []
    for i in g:
        label, classes = str(i), []
        if view == "healthy":
            colour = colour_healthy(i, colour_by)
        elif view == "damage":
            colour = STATE_COLORS[run["y"][i]]
            classes.append(LABELS[run["y"][i]])
        else:  # what the carer sees
            if run["revealed"][i]:
                colour = matplotlib.colors.to_hex(matplotlib.colormaps["RdYlGn"](run["answers"][i] / 5))
                label = f"{run['answers'][i]}/5"
            else:
                colour = NOT_ASKED
        if view != "healthy" and run["revealed"][i]:
            classes.append("asked")
        out.append({"data": {"id": str(i), "label": label, "colour": colour},
                    "position": {"x": 1000 * pos[i][0], "y": 1000 * pos[i][1]},
                    "classes": " ".join(classes)})
    for a, b, d in g.edges(data=True):
        types = [t for t in EDGE_TYPES if t in d["types"]]
        if not set(types) & set(link_types):
            continue
        broken = view == "damage" and run["edge_y"][(min(a, b), max(a, b))] == 0
        out.append({"data": {"id": edge_id(a, b), "source": str(a), "target": str(b),
                             "colour": LINK_COLORS[types[0]]},
                    "classes": "broken" if broken else ""})
    return out


BASE_STYLE = [
    {"selector": "node", "style": {"background-color": "data(colour)", "label": "data(label)", "font-size": 8,
                                   "text-valign": "center", "text-halign": "center", "color": "#1d2433",
                                   "width": 22, "height": 22, "border-width": 1, "border-color": "#ffffff"}},
    {"selector": "edge", "style": {"line-color": "data(colour)", "width": 1.4, "opacity": 0.5,
                                   "curve-style": "straight"}},
    {"selector": ".broken", "style": {"line-style": "dashed", "opacity": 0.12}},
    {"selector": ".lost", "style": {"border-style": "dashed", "border-color": "#7A8190", "border-width": 1.5}},
    {"selector": ".asked", "style": {"border-width": 3, "border-color": "#1d2433", "border-style": "solid"}},
]


def highlight(selected, view, run):
    """Extra style rules that fade everything except the selection and its neighbours."""
    if not selected:
        return BASE_STYLE
    rules = [{"selector": "node", "style": {"opacity": 0.15}}, {"selector": "edge", "style": {"opacity": 0.04}}]
    if selected["kind"] == "edge":
        a, b = selected["source"], selected["target"]
        show, edges = {a, b}, [edge_id(a, b)]
    else:
        i = selected["id"]
        show = {i} | set(g[i])
        edges = [edge_id(i, j) for j in g[i]]
    rules += [{"selector": f'node[id = "{n}"]', "style": {"opacity": 1}} for n in show]
    rules += [{"selector": f'edge[id = "{e}"]', "style": {"opacity": 0.9, "width": 2.4}} for e in edges]
    rules += [{"selector": f'edge.broken[id = "{e}"]', "style": {"opacity": 0.45}} for e in edges]
    if selected["kind"] == "node":
        rules.append({"selector": f'node[id = "{selected["id"]}"]',
                      "style": {"border-width": 4, "border-color": "#F25F5C", "width": 30, "height": 30}})
        path = cue_path(g, run, selected["id"]) if view == "damage" else None
        if path:  # the hint chain to the nearest accessible memory
            rules += [{"selector": f'node[id = "{n}"]', "style": {"opacity": 1}} for n in path]
            rules += [{"selector": f'edge[id = "{edge_id(x, y)}"]',
                       "style": {"opacity": 1, "width": 6, "line-color": "#14898B", "line-style": "solid"}}
                      for x, y in zip(path, path[1:]) if g.has_edge(x, y)]
    return BASE_STYLE + rules


def snippet(i, n=80):
    text = g.nodes[i]["text"]
    return text if len(text) <= n else text[:n] + "…"


def node_details(i, view, run):
    node = g.nodes[i]
    kinds = {t: sum(1 for j in g[i] if t in g[i][j]["types"]) for t in EDGE_TYPES}
    story = (f"retold story {node['group']}, told in {node['mentions']} sessions"
             if node["group"] is not None else "told once")
    parts = [html.H3(f"Memory {i} · session {node['session']}"),
             html.P(f"“{node['text']}”", className="quote"),
             html.Table([html.Tr([html.Td("Type"), html.Td(node["label"] or "-")]),
                         html.Tr([html.Td("Story"), html.Td(story)]),
                         html.Tr([html.Td("Links"), html.Td(f"{g.degree(i)}: " + ", ".join(
                             f"{n} {t}" for t, n in kinds.items() if n))])])]
    if view == "carer":
        parts.append(html.P(f"The carer asked 5 times: answered {run['answers'][i]}/5."
                            if run["revealed"][i] else "Not asked: nothing is known about this memory's answers.",
                            className="box"))
    if view == "damage":
        lab = run["y"][i]
        asked = (f"asked: answered {run['answers'][i]}/5" if run["revealed"][i]
                 else f"not asked (would have answered {run['answers'][i]}/5)")
        rows = [("Label", LABEL_TEXT[lab]), ("State", run["state"][i]), ("Why", CAUSE_TEXT[run["cause"][i]]),
                ("Carer", asked)]
        if lab == 1:
            rows.append(("Steps to a healthy memory", str(run["hops"][i])))
        parts.append(html.Div([html.H4("Hidden answer key"),
                               html.Table([html.Tr([html.Td(k), html.Td(v)]) for k, v in rows])], className="box"))
        path = cue_path(g, run, i)
        if path:
            parts.append(html.H4("Hint chain (thick teal links)"))
            parts.append(html.Ol([html.Li(f"{n} ({LABEL_TEXT[run['y'][n]]}): {snippet(n)}") for n in reversed(path)]))
    neighbours = []
    for j in sorted(g[i]):
        types = ", ".join(t for t in EDGE_TYPES if t in g[i][j]["types"])
        extra = ""
        if view == "damage":
            works = run["edge_y"][(min(i, j), max(i, j))]
            extra = f" · link {'works' if works else 'broken'} · {LABEL_TEXT[run['y'][j]]}"
        neighbours.append(html.Li([html.B(f"{j}"), f" [{types}{extra}] {snippet(j)}"]))
    parts += [html.H4(f"Linked memories ({len(neighbours)})"), html.Ul(neighbours, className="neighbours")]
    return parts


def edge_details(a, b, view, run):
    d = g[a][b]
    rows = [html.Tr([html.Td(t), html.Td(f"weight {d['types'][t]}")]) for t in EDGE_TYPES if t in d["types"]]
    if "terms" in d:
        rows.append(html.Tr([html.Td("shared terms"), html.Td(", ".join(d["terms"]))]))
    if view == "damage":
        rows.append(html.Tr([html.Td("after damage"),
                             html.Td("works" if run["edge_y"][(min(a, b), max(a, b))] else "broken")]))
    return [html.H3(f"Link {a} – {b}"), html.Table(rows),
            html.P([html.B(f"{a}: "), g.nodes[a]["text"]]), html.P([html.B(f"{b}: "), g.nodes[b]["text"]])]


def legend(view, colour_by):
    def item(colour, text, style=None):
        return html.Span([html.Span(className="dot", style={"background": colour, **(style or {})}), text],
                         className="item")
    links = [item(LINK_COLORS[t], f"{t} link") for t in EDGE_TYPES]
    if view == "damage":
        dots = [item(STATE_COLORS[k], LABEL_TEXT[k]) for k in (0, 1, 2)]
        dots += [item("#ffffff", "asked by the carer", {"border": "3px solid #1d2433"}),
                 html.Span("Faint dashed link = broken. Click a hard-to-reach memory to see its hint chain.",
                           className="item")]
    elif view == "carer":
        dots = [item(matplotlib.colors.to_hex(matplotlib.colormaps["RdYlGn"](k / 5)), f"{k}/5") for k in (0, 2, 3, 5)]
        dots.append(item(NOT_ASKED, "not asked"))
    elif colour_by == "route":
        dots = [item(LABEL_COLORS[t], t) for t in ROUTE_TYPES]
    elif colour_by == "story":
        dots = [html.Span("Same colour = tellings of one retold story; grey = told once.", className="item")]
    else:
        dots = [item(colour_healthy(min(g, key=lambda i: g.nodes[i]["session"]), "session"), "early session"),
                item(colour_healthy(max(g, key=lambda i: g.nodes[i]["session"]), "session"), "late session")]
    return dots + links


def slider(id_, label, value):
    return html.Div([html.Label(label),
                     dcc.Slider(id=id_, min=0, max=1, step=0.05, value=value,
                                marks={0: "0", 0.5: "0.5", 1: "1"}, tooltip={"placement": "bottom"})])


app = Dash(__name__, title="Memory map explorer")
app.index_string = app.index_string.replace("</head>", """<style>
body { font-family: system-ui, sans-serif; margin: 0; color: #1d2433; background: #f6f7fa; }
.page { display: flex; height: 100vh; }
.panel { width: 290px; padding: 14px; overflow-y: auto; background: #fff; border-right: 1px solid #e3e6ec; }
.details { width: 380px; padding: 14px; overflow-y: auto; background: #fff; border-left: 1px solid #e3e6ec; font-size: 14px; }
.graph { flex: 1; display: flex; flex-direction: column; }
.panel h4, .details h4 { margin: 16px 0 6px; }
.panel label { font-size: 13px; font-weight: 600; display: block; margin-top: 10px; }
.legend { padding: 6px 12px; font-size: 12px; background: #fff; border-bottom: 1px solid #e3e6ec; }
.item { margin-right: 14px; display: inline-flex; align-items: center; }
.dot { width: 12px; height: 12px; border-radius: 50%; display: inline-block; margin-right: 5px; }
.summary { font-size: 13px; background: #f1f3f7; padding: 8px; border-radius: 6px; margin-top: 12px; }
.quote { font-style: italic; }
.box { background: #f1f3f7; padding: 8px 10px; border-radius: 6px; }
td { padding: 2px 8px 2px 0; vertical-align: top; }
.neighbours { padding-left: 18px; font-size: 13px; }
button { margin-top: 8px; padding: 6px 10px; cursor: pointer; }
</style></head>""")

app.layout = html.Div(className="page", children=[
    html.Div(className="panel", children=[
        html.H3(f"{g.graph['speaker']}'s memory map"),
        html.Div(f"{g.number_of_nodes()} memories, {g.number_of_edges()} links. Scroll to zoom, drag to move, "
                 "click a memory or a link.", style={"fontSize": 13}),
        html.Label("View"),
        dcc.RadioItems(id="view", value="healthy", options=[
            {"label": " Healthy map (model input)", "value": "healthy"},
            {"label": " After damage (hidden answer key)", "value": "damage"},
            {"label": " What the carer sees", "value": "carer"}]),
        html.Label("Colour the healthy map by"),
        dcc.Dropdown(id="colour", value="session", clearable=False, options=[
            {"label": "session (age)", "value": "session"}, {"label": "memory type", "value": "route"},
            {"label": "retold story", "value": "story"}]),
        html.Label("Link types to show"),
        dcc.Checklist(id="links", value=EDGE_TYPES, options=EDGE_TYPES, inline=True),
        html.Label("Find a memory"),
        dcc.Dropdown(id="find", placeholder="type a word…",
                     options=[{"label": f"{i}: {snippet(i, 70)}", "value": i} for i in sorted(g)]),
        html.Button("Clear selection", id="clear"),
        html.H4("Simulator"),
        html.Label("Patient (seed)"),
        html.Div([dcc.Input(id="seed", type="number", min=0, step=1, value=0, style={"width": 80}),
                  html.Button("Next patient →", id="next", style={"marginLeft": 8})]),
        html.Label("Damage starts at"),
        dcc.RadioItems(id="seeds_by", value="age", inline=True, options=[
            {"label": " newest memories ", "value": "age"}, {"label": " random memories", "value": "random"}]),
        slider("p_erase", "Chance a hit memory is erased", DEFAULTS["p_erase"]),
        slider("p_spread", "Chance damage spreads to a linked memory", DEFAULTS["p_spread"]),
        slider("p_break", "Chance a link to a weak memory breaks", DEFAULTS["p_break"]),
        html.Div(id="summary", className="summary"),
    ]),
    html.Div(className="graph", children=[
        html.Div(id="legend", className="legend"),
        cyto.Cytoscape(id="map", layout={"name": "preset"}, stylesheet=BASE_STYLE, minZoom=0.1, maxZoom=4,
                       style={"width": "100%", "flex": "1"}, elements=[]),
    ]),
    html.Div(className="details", id="details", children=[html.P("Click a memory or a link to see it here.")]),
    dcc.Store(id="selected"),
])

SIM_INPUTS = [Input("seed", "value"), Input("seeds_by", "value"), Input("p_erase", "value"),
              Input("p_spread", "value"), Input("p_break", "value")]


def current_run(seed, seeds_by, p_erase, p_spread, p_break):
    return run_for(int(seed or 0), seeds_by, p_erase, p_spread, p_break)


@app.callback(Output("seed", "value"), Input("next", "n_clicks"), State("seed", "value"), prevent_initial_call=True)
def next_patient(_, seed):
    return int(seed or 0) + 1


@app.callback(Output("selected", "data"), Input("map", "tapNodeData"), Input("map", "tapEdgeData"),
              Input("find", "value"), Input("clear", "n_clicks"), prevent_initial_call=True)
def select(node, edge, found, _):
    trigger = ctx.triggered[0]["prop_id"]
    if trigger == "map.tapNodeData" and node:
        return {"kind": "node", "id": int(node["id"])}
    if trigger == "map.tapEdgeData" and edge:
        return {"kind": "edge", "source": int(edge["source"]), "target": int(edge["target"])}
    if trigger == "find.value" and found is not None:
        return {"kind": "node", "id": int(found)}
    return None


@app.callback(Output("map", "elements"), Output("summary", "children"), Output("legend", "children"),
              Input("view", "value"), Input("colour", "value"), Input("links", "value"), *SIM_INPUTS)
def draw(view, colour_by, link_types, *sim):
    run = current_run(*sim)
    counts = [sum(1 for v in run["y"].values() if v == k) for k in (0, 1, 2)]
    broken = sum(1 for ok in run["edge_y"].values() if not ok)
    summary = [html.B(f"Patient {run['seed']}"), html.Br(),
               f"{counts[0]} accessible · {counts[1]} hard to reach · {counts[2]} lost", html.Br(),
               f"{broken} of {len(run['edge_y'])} links broken", html.Br(),
               f"{sum(run['revealed'].values())} memories asked about by the carer"]
    return elements(view, colour_by, link_types, run), summary, legend(view, colour_by)


@app.callback(Output("map", "stylesheet"), Output("details", "children"),
              Input("selected", "data"), Input("view", "value"), *SIM_INPUTS)
def show(selected, view, *sim):
    run = current_run(*sim)
    if not selected:
        return BASE_STYLE, [html.P("Click a memory or a link to see it here.")]
    if selected["kind"] == "edge":
        return highlight(selected, view, run), edge_details(selected["source"], selected["target"], view, run)
    return highlight(selected, view, run), node_details(selected["id"], view, run)


if __name__ == "__main__":
    print("Open http://127.0.0.1:8050 in your browser (Ctrl+C to stop)")
    app.run(debug=False)
