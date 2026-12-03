import React, { useEffect, useState } from 'react';
import { RefreshCw, BookOpen, ShieldAlert, CheckCircle2, XCircle } from 'lucide-react';
import { fetchSkill, reloadSkill } from '../services/api';
import type { SquatSkill } from '../types/analysis';

export const MethodologyView: React.FC = () => {
  const [skill, setSkill] = useState<SquatSkill | null>(null);
  const [reloading, setReloading] = useState(false);
  const [reloadMsg, setReloadMsg] = useState<string | null>(null);

  const load = async () => {
    try {
      const data = await fetchSkill();
      setSkill(data);
    } catch {
      // handled gracefully
    }
  };

  useEffect(() => {
    load();
  }, []);

  const handleReload = async () => {
    setReloading(true);
    setReloadMsg(null);
    try {
      const res = await reloadSkill();
      await load();
      setReloadMsg(`Skill reloaded (v${res.version}, ${res.criteria_count} criteria).`);
    } catch (e) {
      setReloadMsg(e instanceof Error ? e.message : 'Reload failed');
    } finally {
      setReloading(false);
    }
  };

  return (
    <div className="max-w-5xl mx-auto space-y-6">
      <div className="bg-slate-900/75 backdrop-blur-sm border border-slate-800/90 rounded-2xl p-6 md:p-8 space-y-5 shadow-xl">
        <div>
          <h2 className="text-2xl font-bold text-white tracking-tight">Methodology &amp; Limitations</h2>
          <p className="text-sm text-slate-300 mt-1.5 leading-relaxed">
            SquatIQ combines deterministic 2D computer vision (MediaPipe PoseLandmarker + OpenCV barbell tracking)
            with a structured, inspectable assessment skill.
          </p>
        </div>

        <div className="grid md:grid-cols-2 gap-4 text-xs text-slate-300">
          <div className="bg-slate-950/60 border border-slate-800/80 rounded-xl p-5 space-y-2.5">
            <h3 className="font-semibold text-sky-400 text-sm">How Measurements Are Calculated</h3>
            <p>&bull; <strong className="text-white">Squat Depth:</strong> Compares the hip joint vertical position against the estimated top of the patella at the bottom frame.</p>
            <p>&bull; <strong className="text-white">Hip Angle:</strong> Interior angle between torso (hip-to-shoulder) and femur (hip-to-knee).</p>
            <p>&bull; <strong className="text-white">Knee Angle:</strong> Interior angle between femur and tibia (knee-to-ankle).</p>
            <p>&bull; <strong className="text-white">Back Angle:</strong> Angle of torso plane relative to the horizontal floor.</p>
            <p>&bull; <strong className="text-white">Barbell Path:</strong> Shoulder-constrained plate/sleeve detection + template tracking.</p>
          </div>

          <div className="bg-slate-950/60 border border-slate-800/80 rounded-xl p-5 space-y-2.5">
            <div className="flex items-center gap-1.5 font-semibold text-amber-400 text-sm">
              <ShieldAlert className="w-4 h-4" />
              <span>What Single Side-View Video Cannot Assess</span>
            </div>
            <p>&bull; <strong className="text-white">Stance Width &amp; Toe Angle:</strong> Requires front, rear, or overhead camera view.</p>
            <p>&bull; <strong className="text-white">Knees-Out Tracking:</strong> Mediolateral knee alignment cannot be verified from the side.</p>
            <p>&bull; <strong className="text-white">Muscle Activation &amp; Force:</strong> Posterior-chain recruitment and stretch-reflex force cannot be measured visually.</p>
            <p>&bull; <strong className="text-white">Bar Placement &amp; Eye Gaze:</strong> Often occluded by weight plates in side-view footage; marked unassessable when confidence is low.</p>
          </div>
        </div>
      </div>

      {skill && (
        <div className="bg-slate-900/75 backdrop-blur-sm border border-slate-800/90 rounded-2xl p-6 md:p-8 space-y-5 shadow-xl">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-lg font-bold text-white flex items-center gap-2">
                <BookOpen className="w-5 h-5 text-sky-400" />
                Assessment Criteria ({skill.criteria.length} Rules)
              </h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Skill Version {skill.version} &bull; Dynamically reloadable
              </p>
            </div>
            <button
              type="button"
              onClick={handleReload}
              disabled={reloading}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-medium text-white border border-slate-700/80 transition-colors"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${reloading ? 'animate-spin' : ''}`} />
              Reload Skill File
            </button>
          </div>

          {reloadMsg && (
            <p className="text-xs text-emerald-300 bg-emerald-950/40 border border-emerald-800/60 rounded-xl px-3.5 py-2.5">
              {reloadMsg}
            </p>
          )}

          <div className="grid md:grid-cols-2 gap-3.5">
            {skill.criteria.map((c) => (
              <div key={c.criterion_id} className="bg-slate-950/60 border border-slate-800/80 rounded-xl p-4 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-sm text-white">{c.criterion_name}</span>
                </div>
                <p className="text-xs text-slate-400 leading-relaxed">{c.description}</p>
                <div className="pt-1 flex items-center gap-1.5 text-xs">
                  {c.side_view_assessable ? (
                    <>
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                      <span className="text-emerald-300 font-medium">Assessable from side view</span>
                    </>
                  ) : (
                    <>
                      <XCircle className="w-3.5 h-3.5 text-amber-400" />
                      <span className="text-amber-300 font-medium">Not reliably assessable from side view</span>
                    </>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
