const fs = require('node:fs');
const crypto = require('node:crypto');
const path = require('node:path');
const {expectedStages} = require('./github.cjs');
const env = process.env;
function report(mode = 'default', world = 2) {
  return {
    schema: 1, status: 'success', pr: '8', mode, world,
    head_sha: env.CI_HEAD_SHA, base_sha: env.CI_BASE_SHA, trusted_sha: env.CI_TRUSTED_SHA,
    run_id: '100', run_attempt: '2', wheel_sha256: crypto.createHash('sha256').update('test wheel').digest('hex'), source_sha256: 'e'.repeat(64),
    stages: expectedStages(world, mode).map(name => ({ name, status: 'success' })),
  };
}
function writeArtifacts(workspace, result, wheelName = 'test.whl') {
  const auto = result.mode === 'auto';
  const directory = path.join(workspace, 'reports');
  fs.mkdirSync(directory, { recursive: true });
  fs.writeFileSync(path.join(directory, 'result.json'), JSON.stringify(result));
  fs.mkdirSync(path.join(directory, 'package/dist'), { recursive: true });
  fs.writeFileSync(path.join(directory, 'package/dist', wheelName), 'test wheel');
  fs.writeFileSync(path.join(directory, 'package/validation.json'), JSON.stringify({
    ...(result.pr === '' ? { wheel_filename: wheelName } : {}),
    wheel_sha256: result.wheel_sha256, runtime_ranks: 0,
    build_info: { source_sha256: result.source_sha256, megamoe: { enabled: !auto } },
  }));
  const deviceStages = expectedStages(result.world, result.mode).slice(2).filter(stage => stage !== 'megamoe');
  for (const stage of deviceStages) {
    const stageDir = path.join(directory, result.mode, stage);
    fs.mkdirSync(stageDir, { recursive: true });
    for (let rank = 0; rank < result.world; rank++) {
      const [machine, op, size, width] = stage.split('-');
      const dispatch = stage.startsWith('dispatch-');
      fs.writeFileSync(path.join(stageDir, `rank-${rank}.json`), JSON.stringify({
        rank, world_size: result.world, passed: true, source_sha256: result.source_sha256,
        ...(auto ? {
          machine_type: 'mesh_clos', selection_source: 'rootinfo', route: 'all', deduplication: op,
          tokens: 32, hidden: 7168, experts: 256, topk: 6, checks: dispatch ? 72 : 21, dtype: 'both',
          dispatch_checked: true, notify_checked: true, dispatch_dtype: size === 'fp8' ? 'fp8' : 'bf16',
          with_weights: !stage.endsWith('no-weights'),
        } : {
          tokens: Number(size.slice(1)), checks: 4, machine_type: machine,
          hidden: width ? Number(width.slice(1)) : 7168,
          transport: machine === 'mesh_pcie' ? 'mte' : 'udma', check: op,
          selection_source: machine === 'mesh_pcie' ? 'rootinfo' : 'explicit',
        }),
      }));
    }
  }
  if (auto) return;
  const accuracy = Array.from({ length: result.world }, (_, rank) => ({
    rank, total_tokens: 32, checked_token_count: 32, passed: true, counts_equal: true, cumulative_counts_equal: true,
  }));
  for (let rank = 0; rank < result.world; rank++) {
    const directoryForRank = path.join(directory, 'megamoe', `rank_${rank}`);
    fs.mkdirSync(path.join(directoryForRank, 'bs_32'), { recursive: true });
    fs.writeFileSync(path.join(directoryForRank, 'manifest.json'), JSON.stringify({
      rank, ep_size: result.world, mode: 'accuracy', input: 'bf16', routing: 'balanced',
      api: 'fp8_fp4_mega_moe', device_communication: 'shmem_mte',
      build: { source_sha256: result.source_sha256, megamoe: { enabled: true } },
      config: { model: { hidden: 1024, intermediate_hidden: 256, num_experts: 8, num_topk: 2, num_shared_experts: 0 } },
    }));
    fs.writeFileSync(path.join(directoryForRank, 'bs_32', 'accuracy.json'), JSON.stringify(accuracy));
  }
}
const data = report(env.CI_MODE, env.CI_MODE === 'default' ? 4 : 8);
Object.assign(data, {pr: env.CI_PR, run_id: env.GITHUB_RUN_ID, run_attempt: env.GITHUB_RUN_ATTEMPT});
if (env.CI_MODE === 'default' && env.GITHUB_RUN_ATTEMPT === '1') {
  data.status = 'failure';
  data.stages.at(-1).status = 'failure';
  data.error = 'SIMULATED_UNTRUSTED_ERROR_MUST_NOT_APPEAR';
}
writeArtifacts(process.cwd(), data);
