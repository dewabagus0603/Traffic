# GT RECONCILIATION BRIEF (round 5) — CVSIG

Read GT_BRIEF_v2.md first (classes, zone rules, user corrections). Tools: src\ann_view.py (strips with candidates), and
src\render_gt2.py V1 <out.mp4> <f_from> <f_to> to render the merged GT over a frame range (then extract frames with cv2).
Full-video GT renders already exist: _work\gt2\GT2_verify_V1.mp4, GT2_verify_V2.mp4 (box on every frame, label gid cls origin>exit, thin box = occluded).

Input: _work\gt2\merged_<V>.json = list of vehicles
 {gid, keys (source segment items), cls, first_frame, last_frame, origin_zone, exit_zone, confidence, conflicts, occluded, notes, boxes:{"frame":[x1,y1,x2,y2]} (every frame, interpolated)}
Segment sources (more notes): _work\gt2\<V>_s1..s4.json.

Output: write _work\gt2\review_<V>.json = list of edit operations (applied by the Chief's script, do NOT edit merged_*.json):
 {"op":"set","gid":"V1-07","field":"exit_zone","value":"BARAT","evidence":"frames ... show ..."}            # fields: cls, origin_zone, exit_zone, first_frame, last_frame, confidence
 {"op":"kf","gid":"V1-07","kf":[[frame,x1,y1,x2,y2],...],"evidence":"..."}                                 # replace/extend keyframes (boxes re-interpolated between all keyframes)
 {"op":"occluded","gid":"V1-07","spans":[[a,b],...]}
 {"op":"delete","gid":"V1-30","evidence":"same as V1-28 / not a vehicle / bicycle ..."}
 {"op":"merge","gids":["V1-28","V1-30"],"evidence":"..."}
 {"op":"add","cls":"SM","origin_zone":"...","exit_zone":"...","kf":[[frame,x1,y1,x2,y2],...every 5 frames],"occluded":[],"confidence":"high|low","evidence":"..."}
Save the file incrementally (after every few ops). Every op needs evidence (frame numbers you actually viewed).
A vehicle is 'high' only if origin AND exit were seen (or are unambiguous through a short occlusion).
