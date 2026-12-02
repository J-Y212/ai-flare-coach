"""Web app: upload a flare video, get the annotated video and coaching tips.

    pip install gradio
    python -m flare_pose.app                 # opens http://127.0.0.1:7860
    python -m flare_pose.app --share         # temporary public link (Gradio)

Uses `coach.run_coach`, so the result is the same as the command line coach.
Film from the side or the front with the whole body in frame; one flare
attempt per clip works best (several attempts in one clip are coached one by one).
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

DEFAULT_MODEL = "runs/coach/coach.pt"


def _summary_md(report):
    if not report:
        return "No flare found in this clip. Film from the side or front with the whole body in frame."
    out = []
    for i, r in enumerate(report, 1):
        verdict = "✅ SUCCESS" if r.get("success") else "❌ FAIL"
        p = r.get("p_success")
        p = f" (success probability {p:.0%})" if p is not None else ""
        out.append(f"### Attempt {i}: {verdict}{p}")
        out.append(f"Circles: **{r.get('rotations')}** · hip height {r.get('hip_height')} torso · "
                   f"knees {r.get('knee_deg')}° · leg split {r.get('split')} torso")
        if r.get("crash_s") is not None:
            out.append(f"**Crash at {r['crash_s']} s.** Cause: **{r.get('cause_text')}**, "
                       f"starting at {r.get('cause_onset_s')} s.")
        faults = r.get("faults", {})
        if faults:
            ranked = sorted(faults.items(), key=lambda kv: (kv[0] != r.get("cause"), -kv[1]["fraction"]))
            out.append("**What to fix:**")
            for name, fd in ranked[:3]:
                when = ", ".join(f"{a}–{b}s" for a, b in fd["when_s"][:3])
                out.append(f"- **{fd['text']}** ({when}): {fd['tip']}")
        elif r.get("success"):
            out.append("Clean attempt. Next: more circles, or link into airflares.")
    return "\n\n".join(out)


def build(model_path=DEFAULT_MODEL, fps=15, mode="lightweight"):
    import gradio as gr

    from .coach import run_coach

    def analyse(video):
        if not video:
            return None, "Upload a video first.", ""
        out = Path(tempfile.mkdtemp()) / "coached.mp4"
        model = model_path if Path(model_path).exists() else None
        report, text = run_coach(video, model, render_path=str(out), fps=fps, mode=mode)
        return (str(out) if out.exists() else None), _summary_md(report), text

    with gr.Blocks(title="AI Flare Coach") as demo:
        gr.Markdown("# AI Flare Coach\nUpload a video of a flare. The coach finds each attempt, "
                    "says whether it worked, and circles the body part that went wrong.")
        with gr.Row():
            inp = gr.Video(label="Your flare (side or front view, whole body in frame)")
            outv = gr.Video(label="Coached video")
        btn = gr.Button("Coach me", variant="primary")
        summary = gr.Markdown()
        with gr.Accordion("Full report", open=False):
            full = gr.Textbox(lines=18, show_label=False)
        btn.click(analyse, inp, [outv, summary, full])
    return demo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--mode", default="lightweight")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args(argv)
    build(args.model, args.fps, args.mode).launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
