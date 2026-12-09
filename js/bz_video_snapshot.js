/* 视频中 prompt 是实际提交，workflow 保存节点布局与编辑控件。按节点 ID 对齐两份数据。 */
function objectValue(value) {
  try { return typeof value === "string" ? JSON.parse(value) : value; }
  catch { return null; }
}

const STATE_FIELD = {
  CSGlideDeskCS: "desk_data",
  CSGlideCastCS: "h3_data",
  CSGlideH3MediaRackCS: "rack_data",
};

function restoreLegacyPreview(graph, fileName) {
  const match = /_N(\d+)_\d+\.(mp4|mov|m4v|mkv|webm)$/i.exec(fileName);
  const node = match && graph.nodes.find(n => String(n.id) === match[1] && n.type === "banzhangVideoCombine");
  if (!node || graph.extra?.bz_video_output) return;
  const props = node.properties ||= {};
  const old = props.painter_output_cache || {};
  if (old.filename === fileName) return;
  props.painter_output_cache = { filename: fileName, subfolder: "", type: "output" };
  if (old.abs_path && old.filename && old.abs_path.endsWith(old.filename)) {
    props.painter_output_cache.abs_path = old.abs_path.slice(0, -old.filename.length) + fileName;
  }
  if (old.src_path && old.filename && old.src_path.endsWith(old.filename)) {
    props.painter_output_cache.src_path = old.src_path.slice(0, -old.filename.length) + fileName;
  }
  delete props.detail_info_cache;
  delete props.bz_painter_frames;
  delete props.bz_et_cumulative_time;
}

export function restoreVideoWorkflow(graph, prompt, fileName) {
  if (!Array.isArray(graph?.nodes)) return false;
  const fromCombine = Object.values(prompt || {}).some(n => n?.class_type === "banzhangVideoCombine");
  if (!fromCombine && !(fileName && graph.extra?.bz_video_output)) return false;
  const submitted = prompt || {};
  const nodes = new Map(graph.nodes.map(node => [String(node.id), node]));
  const graphLinks = new Map((Array.isArray(graph.links) ? graph.links : []).map(link =>
    Array.isArray(link) ? [link[0], link[1]] : [link.id, link.origin_id]));
  const readState = (node, field) => objectValue(submitted[node?.id]?.inputs?.[field] ??
    node?.widgets_values_named?.[field] ?? node?.widgets_values?.[0]);
  const sourceNode = (node, port) => {
    const link = submitted[node?.id]?.inputs?.[port];
    const slot = node?.inputs?.find(input => input.name === port);
    return nodes.get(String(Array.isArray(link) ? link[0] : graphLinks.get(slot?.link)));
  };
  if (fileName) restoreLegacyPreview(graph, fileName);
  for (const node of graph.nodes) {
    const entry = submitted[node.id];
    if (!fileName && entry?.class_type !== node.type) continue;
    const inputs = entry?.class_type === node.type ? entry.inputs || {} : {};
    const values = node.widgets_values;
    const named = node.widgets_values_named;
    const keys = Object.keys(named || {});
    const ordered = Array.isArray(values) && keys.length === values.length &&
      keys.every((k,i) => JSON.stringify(named[k]) === JSON.stringify(values[i]));
    for (const [i,key] of keys.entries()) {
      if (!Object.hasOwn(inputs,key) || typeof inputs[key] === "object") continue;
      named[key] = inputs[key];
      if (ordered) values[i] = inputs[key];
    }
    const field = STATE_FIELD[node.type];
    if (field && typeof inputs[field] === "string" && Array.isArray(values)) values[0] = inputs[field];
    if (node.type !== "CSGlideCastCS") continue;
    const state = readState(node, field);
    const project = node.properties?.gcast_project;
    if (!state?.chain || !project || !Array.isArray(project.shots)) continue;
    const {shot,clip} = state.chain;
    if (!shot && !clip) continue;
    let idx = project.shots.findIndex(s => (shot && s?.id === shot) || (clip && s?.clip === clip));
    if (idx < 0 && shot && fileName) idx = project.shots.push({ id: shot }) - 1;
    if (idx >= 0) {
      project.idx = idx;
      project.shots[idx].state = state;
    }
    const deskNode = sourceNode(node, "prompt_text");
    const rackNode = sourceNode(deskNode, "参考素材") || sourceNode(node, "refs");
    const desk = deskNode?.type === "CSGlideDeskCS" ? readState(deskNode, "desk_data") : null;
    const rack = rackNode?.type === "CSGlideH3MediaRackCS" ? readState(rackNode, "rack_data") : null;
    const rackFor = (cid, uid) => rack?.segs?.[cid] ?? rack?.segs?.[uid] ?? rack?.segs?.[`__new__${uid}`];
    const textFor = (cid, uid) => desk?.segs?.[cid] ?? desk?.segs?.[uid] ?? desk?.segs?.[`__new__${uid}`];
    const currentRack = rackFor(clip, shot) ?? (rack?.slots && (!rack.cur || [clip, shot, `__new__${shot}`].includes(rack.cur))
      ? { slots: rack.slots, fps: rack.fps, audio_out: rack.audio_out } : project.shots[idx]?.rack);
    if (idx >= 0 && currentRack) project.shots[idx].rack = currentRack;
    if (fileName) node.properties.bz_video_restore = {
      fileName, state, desk, rack: currentRack, position: idx,
      name: project.shots[idx]?.name, off: project.shots[idx]?.off,
      text: textFor(clip, shot) ?? desk?.pending_seg ?? state.prompt,
      segments: project.shots.flatMap((s, i) => {
        if (!s?.id || i === idx) return [];
        const cid = s.state?.chain?.clip || s.clip;
        return [{ shot: s.id, clip: cid, state: s.state, name: s.name, off: s.off, position: i,
          rack: rackFor(cid, s.id) ?? s.rack, text: textFor(cid, s.id) }];
      }),
    };
  }
  return true;
}
