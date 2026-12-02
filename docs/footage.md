# Flare footage candidates (successful vs failed)

**Read this first.** I could not watch these videos: my sandbox is blocked from YouTube, so I can't download them, see the frames or give per-attempt timestamps. The labels below come from each video's title and description (checked on the page where YouTube allowed it). Treat them as "where to look", and confirm each attempt by eye when you trim it. Camera angle is unknown for all of them until someone watches.

**Licensing.** All are standard YouTube licence (none says Creative Commons). Downloading for a private class project is a grey area under YouTube's Terms of Service. Don't redistribute the clips. In the report, cite them and show only your own skeleton plots or short stills.

## Likely FAILED / flawed attempts

| # | URL | Expected label | What it is | Notes |
|---|---|---|---|---|
| F1 | https://www.youtube.com/watch?v=VpRCcXZoPP0 | fail (demonstrated mistakes) | Breakdance Decoded, "4 Common Flare Mistakes (Spot And Correct Them)", 2016 | Best fail source. A coach shows each mistake on purpose, so you also get a named failure type (hips low, etc.) per clip. |
| F2 | https://www.youtube.com/watch?v=esIS0N7YMCI | fail + fixed | Coach Sambo, "Flare Mistakes + Fix", 2023 | Student (Bboy XL) demonstrates mistakes and the fixed version. Gives paired fail/success clips from the same dancer and camera. |
| F3 | https://www.youtube.com/watch?v=DoGCp-SRikc | mixed, mostly fail early | Ahmad Hannan, "Flare Progress Full (uncut)", 2022 | One learner from 2017 to 2021. Early parts should be failed attempts, later parts successful. Uncut, so lots of attempts. |
| F4 | https://www.youtube.com/watch?v=knXqd-C2F5k | fail | NonStopNeal, "Flare Training Day 1", 2011 | Beginner's first day. Old upload, probably low resolution. |
| F5 | https://www.youtube.com/watch?v=RtVZxpniU8o | fail | "Air-flare progress Day 1" | Page did not load. Note this is airflare, not flare; use only if you widen the scope. |
| F6 | https://www.youtube.com/watch?v=Q5gb8h8xE1g | fail | "First Day of Learning Flares and Windmills" | Page did not load. Has windmills too, so trim carefully. |
| F7 | https://www.youtube.com/watch?v=VUYgSwAGU84 | mixed | "Flare Progression 1 Year Breakdance" | Page did not load. Progress montage, so early fail and later success. |

## Likely SUCCESSFUL flares

| # | URL | Expected label | What it is | Notes |
|---|---|---|---|---|
| S1 | https://www.youtube.com/watch?v=wpSYb9BHGng | success | stance, "Thomas (flares) ft. Yosshi // SLO-MO.stance", 2015 | Slow motion, single dancer, clean background. Very good for checking pose quality. Remember to fix fps (it's slowed down) if you use velocities. |
| S2 | https://www.youtube.com/watch?v=aZqmAUnrpbk | success | "Flare Battle (40 Flares) at World Bboy Classic 2017" | Many consecutive good flares, but a battle circle, so crowds. Crop or trim. |
| S3 | https://www.youtube.com/watch?v=qkrJ6GnMrb0 | success | "Awesome Breakdance Flare Compilation" | Many dancers and angles. May include some crashes, worth checking. |
| S4 | https://www.youtube.com/watch?v=U9fwIe6Cgjk | success | "Kurt Thomas Flares" | Gymnastics origin of the move. Old footage. |
| S5 | https://www.youtube.com/watch?v=acK8yFnASjg | success | Pommel horse flairs | Gymnastics, on a pommel horse rather than floor. Different domain; use as extra or skip. |
| S6 | https://www.youtube.com/watch?v=zAPoR8bWF8g | success | "Women can flair too!" | Gymnastics. |
| S7 | https://www.youtube.com/watch?v=hfPTsdVQLTQ | success | "Floor Flares to Breakdance Variation" | Gymnastics floor flares and bboy variant. |
| S8 | https://www.youtube.com/watch?v=cpImjWHoc8U | success (demo) | "How To Flare" with B-Boy Lil G | Tutorial. Demo flares are usually filmed single-person, side/front, in a studio. |
| S9 | https://www.youtube.com/watch?v=8w2OAzzwl84 | success (demo) | "Learn How to do Flares - Step-By-Step Tutorial" | Tutorial demos. |

Other tutorials with demo flares, if you need more: https://www.youtube.com/watch?v=O-KQiLSTxxo, https://www.youtube.com/watch?v=Sz5rd22PCSI, https://www.youtube.com/watch?v=HdYctcKB8oQ, https://www.youtube.com/watch?v=BA8R4ddUvX4, and the playlist https://www.youtube.com/playlist?list=PLROMY2Kqonzv0PpNgoy0C8vkT5ZGwjdG0.

## Suggested labeling rule (so labels are consistent)

* **Success:** at least 2 consecutive full rotations, hips stay above shoulder height at the top of each circle, legs straight and apart, no knee or hip touching the floor.
* **Fail:** the attempt ends in under 2 rotations, or hips/legs drop and touch the floor, or the dancer bails out of the move.
* One clip = one attempt, trimmed with `--start/--end`.

## Real keypoint data you can use right now: BRACE

BRACE (ECCV 2022, https://github.com/dmoltisanti/brace) is a breakdancing dataset from Red Bull BC One battles with COCO-17 keypoints (the same order as flare_pose). Its labels are only toprock / footwork / powermove, so it has no flare or success/fail labels, but it is real power-move pose data.

I downloaded it, converted all **462 powermove segments** to flare_pose's raw format with `brace_to_raw.py`, and ran them through the pipeline with `--from-raw`. All 462 produced a (64, 17, 4) tensor with no NaNs, with 100% person coverage. That shows the normalization, swap fix and resampling work on real power-move skeletons (it doesn't test the pose model). Results: `brace_powermove_tensors.zip`. The file name holds the YouTube id and frame range, so you can look up any segment and pick out the flares by eye. BRACE fps was assumed to be 30.

## Downloading and running on your machine

```bash
pip install yt-dlp
bash download_clips.sh                     # into clips_raw/
python -m flare_pose clips_raw/fail_VpRCcXZoPP0.mp4 -o out/ --start 12.0 --end 16.5 --overlay --plot
```
