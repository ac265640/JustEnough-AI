import { Background, Handle, Position, ReactFlow, type Edge, type Node, type NodeProps } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useMemo } from "react";
import { ms, usd, type NodeRun, type PlanGraph } from "./api";

type Data = { label: string; kind: string; status: string; detail: string };

function GraphNode({ data }: NodeProps<Node<Data>>) {
  return (
    <div className={`rfnode ${data.status}`}>
      <Handle type="target" position={Position.Left} style={{ opacity: 0 }} />
      <div className="t">{data.label}</div>
      <div className="s">{data.kind}</div>
      <div className="s">{data.detail}</div>
      <Handle type="source" position={Position.Right} style={{ opacity: 0 }} />
    </div>
  );
}

const nodeTypes = { je: GraphNode };

/** Executed plans laid out left to right by topological layer; repairs stack below the initial plan. */
export function Dag({ plans, runs }: { plans: PlanGraph[]; runs: NodeRun[] }) {
  const { nodes, edges } = useMemo(() => {
    const ns: Node<Data>[] = [];
    const es: Edge[] = [];
    const runOf = (id: string, step: number) => {
      const matches = runs.filter((r) => r.node === id || r.node.startsWith(`${id}~`));
      return matches[Math.min(step, matches.length - 1)];
    };
    plans.forEach((p, row) => {
      const depth: Record<string, number> = {};
      const order = [...p.nodes.map((n) => n.id)];
      for (let pass = 0; pass < order.length; pass++)
        for (const e of p.edges) depth[e.dst] = Math.max(depth[e.dst] ?? 0, (depth[e.src] ?? 0) + 1);
      const perCol: Record<number, number> = {};
      for (const n of p.nodes) {
        const col = depth[n.id] ?? 0;
        const k = (perCol[col] = (perCol[col] ?? -1) + 1);
        const run = runOf(n.id, p.step);
        ns.push({
          id: `${row}:${n.id}`,
          type: "je",
          position: { x: 30 + col * 190, y: 20 + row * 150 + k * 62 },
          data: {
            label: n.id + (n.id === p.output ? " ★" : ""),
            kind: n.node,
            status: run?.status ?? "skipped",
            detail: run ? `${ms(run.ms)} · ${usd(run.cost_usd)}` : "reused / not run",
          },
        });
      }
      for (const e of p.edges)
        es.push({ id: `${row}:${e.src}-${e.dst}-${e.port}`, source: `${row}:${e.src}`, target: `${row}:${e.dst}`, label: e.port,
                  labelStyle: { fontSize: 10, fill: "#7f8d91" }, animated: row === plans.length - 1 });
      if (row > 0) {
        const prevOut = `${row - 1}:${plans[row - 1].output}`;
        es.push({ id: `repair-${row}`, source: prevOut, target: `${row}:${p.nodes[0].id}`, label: p.label,
                  style: { strokeDasharray: "4 3", stroke: "#e7b46a" }, labelStyle: { fontSize: 10, fill: "#e7b46a" } });
      }
    });
    return { nodes: ns, edges: es };
  }, [plans, runs]);

  if (!plans.length) return <div className="empty">Run a request to see its graph.</div>;
  return (
    <div className="dag">
      <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} fitView proOptions={{ hideAttribution: true }}
                 nodesDraggable={false} nodesConnectable={false}>
        <Background gap={18} color="#26302f" />
      </ReactFlow>
    </div>
  );
}
