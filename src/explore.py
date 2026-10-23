"""Explore one person's memory map in the browser: zoom in and out, click memories and links, and run the
damage simulator (src/simulator.py) for any patient and severity.

Run from the main folder:
    python src/explore.py                 (Calvin)
    python src/explore.py Melanie
    python src/explore.py John conv-41
then open http://127.0.0.1:8050 in a browser. Building the map takes about half a minute.

Three views:
    Healthy map           the map the model sees
    After damage          the simulator's hidden answer key (the model never sees this)
    What the carer sees   the healthy map plus the recall tries of the memories that were asked about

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
from simulator import SEVERITY, Simulator, add_importance

STATE_COLORS = {"accessible": "#14898B", "hard": "#E8853A", "lost": "#C9CED6"}  # as on the slides
NOT_ASKED = "#E6E8EC"
LABEL_TEXT = {"accessible": "accessible", "hard": "hard to reach", "lost": "lost"}
TRY_TEXT = {"free_recall": "came back without a cue", "cued_recall": "came back with the cue",
            "no_recall": "did not come back"}

name = sys.argv[1] if len(sys.argv) > 1 else "Calvin"
conv = sys.argv[2] if len(sys.argv) > 2 else None
print("Building the memory map (about half a minute) ...")
g = load_graph(name, conv)
try:
    g = add_importance(g)
except FileNotFoundError:
    # only people with reviewed important memories have these files, everyone else has none
    print(f"No reviewed important memories for {name}, so no memory gets extra toughness")
    for i in g:
        g.nodes[i].update(episode=None, role=None, retold=False, mentions=1, significance=1)
pos = nx.spring_layout(g, seed=0, k=0.35)  # the same layout as one_person.py, so it matches the pictures
SESSIONS = max(g.nodes[i]["session"] for i in g)

# one simulator per damage pattern, each calibrates a severity the first time it is used
SIMULATORS = {"realistic": Simulator(g), "random": Simulator(g, shuffle_damage=True)}


def edge_id(a, b):
    return f"{min(a, b)}-{max(a, b)}"


@lru_cache(maxsize=64)
def run_for(seed, severity, pattern):
    return SIMULATORS[pattern].run(severity, seed)


def cue_path(run, memory):
    """For a hard-to-reach memory: the chain of cues from it to an accessible memory, as a list
    [memory, cue, cue of the cue, ..., accessible one]. None for any other memory."""
    if run.labels[memory] != "hard":
        return None
    path = [memory]
    while path[-1] in run.cue:
        path.append(run.cue[path[-1]])
    return path


def recalled(run, i):
    """How many of a memory's recall tries came back, with or without a cue."""
    return sum(1 for result in run.tries[i] if result != "no_recall")


def why(run, i):
    """Why the memory got its label, in words."""
    if run.labels[i] == "accessible":
        return "comes back without a cue"
    if run.labels[i] == "hard":
        return "comes back with a cue, through a chain of working links"
    if run.damage[i] >= run.erase_threshold:
        return "erased: too much damage"
    return "not erased, but no chain of working links leads to a memory they can recall"


def colour_healthy(i, colour_by):
    node = g.nodes[i]
    if colour_by == "route":
        return LABEL_COLORS.get(node["label"], "#9AA0A6")
    if colour_by == "story":
        if node["episode"] is None:
            return NOT_ASKED
        return matplotlib.colors.to_hex(matplotlib.colormaps["tab20"](node["episode"] % 20))
    return matplotlib.colors.to_hex(matplotlib.colormaps["viridis"]((node["session"] - 1) / max(SESSIONS - 1, 1)))


def elements(view, colour_by, link_types, run):
    out = []
    for i in g:
        label, classes = str(i), []
        if view == "healthy":
            colour = colour_healthy(i, colour_by)
        elif view == "damage":
            colour = STATE_COLORS[run.labels[i]]
            classes.append(run.labels[i])
        else:  # what the carer sees
            if i in run.tries:
                share = recalled(run, i) / len(run.tries[i])
                colour = matplotlib.colors.to_hex(matplotlib.colormaps["RdYlGn"](share))
                label = f"{recalled(run, i)}/{len(run.tries[i])}"
            else:
                colour = NOT_ASKED
        if view != "healthy" and i in run.tries:
            classes.append("asked")
        out.append({"data": {"id": str(i), "label": label, "colour": colour},
                    "position": {"x": 1000 * pos[i][0], "y": 1000 * pos[i][1]},
                    "classes": " ".join(classes)})
    for a, b, d in g.edges(data=True):
        types = [t for t in EDGE_TYPES if t in d["types"]]
        if not set(types) & set(link_types):
            continue
        broken = view == "damage" and run.link_labels[(min(a, b), max(a, b))] == "broken"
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
        path = cue_path(run, selected["id"]) if view == "damage" else None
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
    if node["episode"] is None:
        story = "not an important memory"
    else:
        why_important = "retold" if node["retold"] else "significant"
        story = (f"important episode {node['episode']} ({why_important}), {node['role']}, "
                 f"told in {node['mentions']} session{'s' if node['mentions'] > 1 else ''}")
    parts = [html.H3(f"Memory {i} · session {node['session']}"),
             html.P(f"“{node['text']}”", className="quote"),
             html.Table([html.Tr([html.Td("Type"), html.Td(node["label"] or "-")]),
                         html.Tr([html.Td("Story"), html.Td(story)]),
                         html.Tr([html.Td("Links"), html.Td(f"{g.degree(i)}: " + ", ".join(
                             f"{n} {t}" for t, n in kinds.items() if n))])])]
    if view == "carer":
        if i in run.tries:
            parts.append(html.Div([html.P(f"The carer asked {len(run.tries[i])} times:"),
                                   html.Ol([html.Li(TRY_TEXT[result]) for result in run.tries[i]])],
                                  className="box"))
        else:
            parts.append(html.P("Not asked: nothing is known about this memory's recall.", className="box"))
    if view == "damage":
        label = run.labels[i]
        asked = (f"asked: {recalled(run, i)}/{len(run.tries[i])} tries came back" if i in run.tries
                 else "not asked")
        rows = [("Label", LABEL_TEXT[label]), ("Why", why(run, i)),
                ("Damage", f"{run.damage[i]:.2f} (erased from {run.erase_threshold:.2f})"),
                ("Toughness", f"{run.toughness[i]:.2f}"), ("Carer", asked)]
        if label == "hard":
            rows.append(("Steps to a memory they can recall", str(run.hops[i])))
        parts.append(html.Div([html.H4("Hidden answer key"),
                               html.Table([html.Tr([html.Td(k), html.Td(v)]) for k, v in rows])], className="box"))
        path = cue_path(run, i)
        if path:
            parts.append(html.H4("Hint chain (thick teal links)"))
            parts.append(html.Ol([html.Li(f"{n} ({LABEL_TEXT[run.labels[n]]}): {snippet(n)}")
                                  for n in reversed(path)]))
    neighbours = []
    for j in sorted(g[i]):
        types = ", ".join(t for t in EDGE_TYPES if t in g[i][j]["types"])
        extra = ""
        if view == "damage":
            works = run.link_labels[(min(i, j), max(i, j))] == "working"
            extra = f" · link {'works' if works else 'broken'} · {LABEL_TEXT[run.labels[j]]}"
        neighbours.append(html.Li([html.B(f"{j}"), f" [{types}{extra}] {snippet(j)}"]))
    parts += [html.H4(f"Linked memories ({len(neighbours)})"), html.Ul(neighbours, className="neighbours")]
    return parts


def edge_details(a, b, view, run):
    d = g[a][b]
    rows = [html.Tr([html.Td(t), html.Td(f"weight {d['types'][t]}")]) for t in EDGE_TYPES if t in d["types"]]
    if "terms" in d:
        rows.append(html.Tr([html.Td("shared terms"), html.Td(", ".join(d["terms"]))]))
    link = (a, b) if (a, b) in run.strength else (b, a)
    rows.append(html.Tr([html.Td("combined weight"), html.Td(f"{SIMULATORS['realistic'].weights[link]:.2f}")]))
    if view == "damage":
        rows.append(html.Tr([html.Td("after damage"),
                             html.Td(f"{run.link_labels[(min(a, b), max(a, b))]}, "
                                     f"strength {run.strength[link]:.2f}")]))
    return [html.H3(f"Link {a} – {b}"), html.Table(rows),
            html.P([html.B(f"{a}: "), g.nodes[a]["text"]]), html.P([html.B(f"{b}: "), g.nodes[b]["text"]])]


def legend(view, colour_by):
    def item(colour, text, style=None):
        return html.Span([html.Span(className="dot", style={"background": colour, **(style or {})}), text],
                         className="item")
    links = [item(LINK_COLORS[t], f"{t} link") for t in EDGE_TYPES]
    if view == "damage":
        dots = [item(STATE_COLORS[k], LABEL_TEXT[k]) for k in STATE_COLORS]
        dots += [item("#ffffff", "asked by the carer", {"border": "3px solid #1d2433"}),
                 html.Span("Faint dashed link = broken. Click a hard-to-reach memory to see its hint chain.",
                           className="item")]
    elif view == "carer":
        dots = [item(matplotlib.colors.to_hex(matplotlib.colormaps["RdYlGn"](k / 5)), f"{k}/5 came back")
                for k in (0, 2, 3, 5)]
        dots.append(item(NOT_ASKED, "not asked"))
    elif colour_by == "route":
        dots = [item(LABEL_COLORS[t], t) for t in ROUTE_TYPES]
    elif colour_by == "story":
        dots = [html.Span("Same colour = one important episode (its tellings share one fate); grey = not "
                          "important.", className="item")]
    else:
        dots = [item(colour_healthy(min(g, key=lambda i: g.nodes[i]["session"]), "session"), "early session"),
                item(colour_healthy(max(g, key=lambda i: g.nodes[i]["session"]), "session"), "late session")]
    return dots + links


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
            {"label": "important episode", "value": "story"}]),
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
        html.Label("Severity"),
        dcc.RadioItems(id="severity", value="medium", inline=True,
                       options=[{"label": f" {severity} ", "value": severity} for severity in SEVERITY]),
        html.Label("Damage pattern"),
        dcc.RadioItems(id="pattern", value="realistic", options=[
            {"label": " realistic (newest first, tough memories hold)", "value": "realistic"},
            {"label": " random (the control)", "value": "random"}]),
        html.Div("The first run of a severity takes a few seconds (calibration).", style={"fontSize": 12}),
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

SIM_INPUTS = [Input("seed", "value"), Input("severity", "value"), Input("pattern", "value")]


def current_run(seed, severity, pattern):
    return run_for(int(seed or 0), severity, pattern)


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
    counts = [sum(1 for label in run.labels.values() if label == k) for k in STATE_COLORS]
    broken = sum(1 for label in run.link_labels.values() if label == "broken")
    summary = [html.B(f"Patient {int(sim[0] or 0)}, {run.severity}"), html.Br(),
               f"{counts[0]} accessible · {counts[1]} hard to reach · {counts[2]} lost", html.Br(),
               f"{broken} of {len(run.link_labels)} links broken", html.Br(),
               f"{len(run.observed)} memories asked about by the carer"]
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