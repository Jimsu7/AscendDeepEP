// Copyright (c) 2026, Lu Lu
const fs = require('node:fs');
const crypto = require('node:crypto');
const path = require('node:path');
const standardChecks = {
  // Preserve the existing required context configured in branch protection.
  gate: 'DeepEP / A5 HT',
  groups: [
    ['DeepEP / NPU / Environment and Package', /^(environment|package)$/],
    ['DeepEP / Mesh PCIe / Dispatch', /^mesh_pcie-dispatch-/],
    ['DeepEP / Mesh PCIe / Combine', /^mesh_pcie-combine-/],
    ['DeepEP / Global Clos / Dispatch', /^global_clos-dispatch-/],
    ['DeepEP / Global Clos / Combine', /^global_clos-combine-/],
    ['DeepEP / MegaMoE', /^megamoe$/],
  ],
};
const autoChecks = {
  gate: 'DeepEP / Auto HT',
  groups: [
    ['DeepEP / Auto / Environment and Package', /^(environment|package)$/],
    ['DeepEP / Auto / Dispatch', /^dispatch-/],
    ['DeepEP / Auto / Combine', /^combine-/],
  ],
};

function checksFor(mode) {
  return mode === 'auto' ? autoChecks : standardChecks;
}

function contextsFor(mode) {
  const { gate, groups } = checksFor(mode);
  return [gate, ...groups.map(([name]) => name)];
}

function request(env) {
  if (!/^[1-9][0-9]*$/.test(env.CI_PR || '') || !Number.isSafeInteger(Number(env.CI_PR))) {
    throw new Error('Invalid PR number');
  }
  if (!['default', 'auto'].includes(env.CI_MODE)) throw new Error('Invalid CI mode');
  return { pull_number: Number(env.CI_PR), mode: env.CI_MODE };
}

function expectedStages(world, mode) {
  if (![2, 4, 8].includes(world)) throw new Error('Expected EP2, EP4 or EP8');
  const setup = ['environment', 'package'];
  if (mode === 'auto') {
    return [...setup, ...['server', ...(world === 8 ? ['rank'] : [])].flatMap(dedup => [
      `dispatch-${dedup}`, `combine-${dedup}-bf16`, `combine-${dedup}-fp8`, `combine-${dedup}-no-weights`,
    ])];
  }
  if (mode !== 'default') throw new Error('Unknown NPU suite');
  const ops = ['dispatch', 'combine'];
  const mte = [32, 257].flatMap(t => ops.map(op => `mesh_pcie-${op}-t${t}`));
  const udma = [8192, 16384].flatMap(t =>
    [2816, 6144, 7168].flatMap(h => ops.map(op => `global_clos-${op}-t${t}-h${h}`)));
  return [...setup, ...mte, ...udma, 'megamoe'];
}

function validateProgress(report, env) {
  const expected = {
    schema: 1, head_sha: env.CI_HEAD_SHA, base_sha: env.CI_BASE_SHA,
    trusted_sha: env.CI_TRUSTED_SHA, run_id: env.GITHUB_RUN_ID,
    run_attempt: env.GITHUB_RUN_ATTEMPT, mode: env.CI_MODE, pr: env.CI_PR,
  };
  for (const [key, value] of Object.entries(expected)) {
    if (report[key] !== value) throw new Error(`Report identity mismatch: ${key}`);
  }
  if (!['success', 'failure'].includes(report.status)) throw new Error('Invalid NPU report result');
  const stages = expectedStages(report.world, report.mode);
  if (!Array.isArray(report.stages) || report.stages.length > stages.length ||
      report.stages.some((s, i) => s?.name !== stages[i] ||
        (s.status !== 'success' && !(s.status === 'failure' && report.status === 'failure' &&
          ((i >= 2 && report.mode !== 'auto') || i === report.stages.length - 1))))) {
    throw new Error('Invalid or out-of-order NPU stages');
  }
}

function validateReport(report, env) {
  validateProgress(report, env);
  if (report.status !== 'success') throw new Error('NPU execution did not succeed');
  if (!/^[a-f0-9]{64}$/.test(report.wheel_sha256 || '') ||
      !/^[a-f0-9]{64}$/.test(report.source_sha256 || '')) throw new Error('Missing artifact identity');
  if (report.stages.length !== expectedStages(report.world, report.mode).length) {
    throw new Error('Required NPU stages are missing');
  }
}

function readReport(filename) {
  const stat = fs.lstatSync(filename);
  if (!stat.isFile() || stat.size > 1024 * 1024) throw new Error('Invalid report file type or size');
  return JSON.parse(fs.readFileSync(filename, 'utf8'));
}

function validateRanks(root, report, check) {
  const auto = report.mode === 'auto';
  const directory = `${root}/${report.mode}/${check}`;
  const reports = fs.readdirSync(directory).filter(name => /^rank-.*\.json$/.test(name));
  if (reports.length !== report.world) throw new Error(`Wrong rank report count for ${check}`);
  const parts = check.split('-');
  const machine = auto ? 'mesh_clos' : parts[0];
  const expectedSources = machine === 'global_clos' ? ['explicit'] : ['rootinfo', 'dcmi_board_rule'];
  const tokens = auto ? 32 : Number(parts[2].slice(1));
  const hidden = machine === 'global_clos' ? Number(parts[3].slice(1)) : 7168;
  for (let rank = 0; rank < report.world; rank++) {
    const data = readReport(`${directory}/rank-${rank}.json`);
    if (data.rank !== rank || data.world_size !== report.world || data.passed !== true ||
        !Number.isInteger(data.checks) || data.checks < 1 || data.source_sha256 !== report.source_sha256 ||
        data.tokens !== tokens || data.hidden !== hidden || data.machine_type !== machine ||
        !expectedSources.includes(data.selection_source)) {
      throw new Error(`Invalid rank evidence for ${check}, rank ${rank}`);
    }
    if (auto) {
      const [op, dedup] = parts;
      const dispatch = op === 'dispatch';
      if (data.deduplication !== dedup || data.topk !== 6 || data.experts !== 256 ||
          data.route !== 'all' || data.checks !== (dispatch ? 72 : 21) ||
          (dispatch ? data.dtype !== 'both' :
            data.dispatch_checked !== true || data.notify_checked !== true ||
            data.dispatch_dtype !== (check.endsWith('-fp8') ? 'fp8' : 'bf16') ||
            data.with_weights !== !check.endsWith('-no-weights'))) {
        throw new Error(`Incomplete automatic Mesh+Clos evidence for ${check}, rank ${rank}`);
      }
    } else if (data.checks !== 4 || data.check !== parts[1] ||
               data.transport !== (machine === 'mesh_pcie' ? 'mte' : 'udma')) {
      throw new Error(`Invalid rank evidence for ${check}, rank ${rank}`);
    }
  }
}

function validateMegaMoE(root, report) {
  const directory = `${root}/megamoe`;
  for (let rank = 0; rank < report.world; rank++) {
    const rankPath = `${directory}/rank_${rank}`;
    const manifest = readReport(`${rankPath}/manifest.json`);
    const model = manifest.config?.model;
    if (manifest.rank !== rank || manifest.ep_size !== report.world || manifest.mode !== 'accuracy' ||
        manifest.input !== 'bf16' || manifest.routing !== 'balanced' || manifest.api !== 'fp8_fp4_mega_moe' ||
        manifest.device_communication !== 'shmem_mte' || manifest.build?.source_sha256 !== report.source_sha256 ||
        manifest.build?.megamoe?.enabled !== true || model?.hidden !== 1024 || model.intermediate_hidden !== 256 ||
        model.num_experts !== 8 || model.num_topk !== 2 || model.num_shared_experts !== 0) {
      throw new Error(`Invalid MegaMoE manifest for rank ${rank}`);
    }
    const accuracy = readReport(`${rankPath}/bs_32/accuracy.json`);
    if (!Array.isArray(accuracy) || accuracy.length !== report.world ||
        accuracy.some((item, index) => item?.rank !== index || item.passed !== true ||
          item.total_tokens !== 32 || item.checked_token_count !== 32 ||
          item.counts_equal !== true || item.cumulative_counts_equal !== true)) {
      throw new Error(`Invalid MegaMoE accuracy evidence for rank ${rank}`);
    }
  }
}

async function validateArtifacts(root, report) {
  const directory = `${root}/package/dist`;
  const wheels = fs.readdirSync(directory).filter(name => name.endsWith('.whl'));
  if (wheels.length !== 1) throw new Error('Expected exactly one wheel artifact');
  const hash = crypto.createHash('sha256');
  for await (const chunk of fs.createReadStream(`${directory}/${wheels[0]}`)) hash.update(chunk);
  if (hash.digest('hex') !== report.wheel_sha256) throw new Error('Archived wheel checksum mismatch');
  const validation = readReport(`${root}/package/validation.json`);
  // Dated builds record the filename. Changing the build tag alone leaves the checksum unchanged.
  if (report.pr === '' && validation.wheel_filename !== wheels[0]) {
    throw new Error('Archived wheel filename mismatch');
  }
  if (validation.wheel_sha256 !== report.wheel_sha256 ||
      validation.build_info?.source_sha256 !== report.source_sha256 || validation.runtime_ranks !== 0 ||
      validation.build_info?.megamoe?.enabled !== (report.mode !== 'auto')) {
    throw new Error('Package validation identity mismatch');
  }
}

async function markPending({ github, context }) {
  const pr = context.payload.pull_request;
  const { data } = await github.rest.repos.getCombinedStatusForRef({
    ...context.repo, ref: pr.head.sha, per_page: 100,
  });
  const initialized = new Set(data.statuses.map(status => status.context));
  for (const name of contextsFor('default').filter(name => !initialized.has(name))) {
    await github.rest.repos.createCommitStatus({
      ...context.repo, sha: pr.head.sha, context: name, state: 'pending', target_url: pr.html_url,
      description: 'Awaiting a collaborator to run /run-npu-ci',
    });
  }
}

function runUrl(context) {
  return `${context.serverUrl}/${context.repo.owner}/${context.repo.repo}/actions/runs/${context.runId}`;
}

async function requireTriggerAccess(github, repo, username, minimumPermission) {
  if (!username) throw new Error('The NPU run must identify its requester');
  const { data } = await github.rest.repos.getCollaboratorPermissionLevel({ ...repo, username });
  // GitHub reports Maintain as write in the base permission field.
  if (data.permission !== 'admin' && data.permission !== minimumPermission) {
    throw new Error(`Repository ${minimumPermission} access is required`);
  }
}

async function getReadyPullRequest(github, repo, pull_number, defaultBranch) {
  const { data: pr } = await github.rest.pulls.get({ ...repo, pull_number });
  if (pr.state !== 'open' || pr.draft || !pr.head.repo || pr.base.ref !== defaultBranch) {
    throw new Error('Expected an open, ready PR targeting the default branch');
  }
  return pr;
}

async function dispatchFromComment({ github, context }) {
  const match = context.payload.comment.body.trim().match(/^\/run-npu-ci(?:\s+(auto))?$/);
  if (!match) return;

  const { actor, issue, repo } = context;
  await requireTriggerAccess(github, repo, actor, 'write');
  const { data } = await github.rest.repos.get(repo);
  await getReadyPullRequest(github, repo, issue.number, data.default_branch);
  await github.rest.actions.createWorkflowDispatch({
    ...repo, workflow_id: 'npu-ci.yml', ref: data.default_branch,
    inputs: { pr_number: String(issue.number), ci_mode: match[1] || 'default', requested_by: actor },
  });
}

async function prepare({ github, context, core, env }) {
  const { pull_number, mode } = request(env);
  const actor = env.CI_TRIGGERING_ACTOR || context.actor;
  const dispatchedByBot = actor === 'github-actions[bot]';
  const username = dispatchedByBot ? env.CI_REQUESTED_BY : actor;
  await requireTriggerAccess(github, context.repo, username, dispatchedByBot ? 'write' : 'admin');
  const { data: repo } = await github.rest.repos.get(context.repo);
  if (context.ref !== `refs/heads/${repo.default_branch}`) throw new Error('Run the default branch CI definition');
  const pr = await getReadyPullRequest(github, context.repo, pull_number, repo.default_branch);
  const { data: branch } = await github.rest.repos.getBranch({ ...context.repo, branch: pr.base.ref });
  for (const sha of [pr.head.sha, branch.commit.sha]) {
    if (!/^[a-f0-9]{40}$/.test(sha)) throw new Error('Invalid source revision');
  }
  if (branch.commit.sha !== env.CI_TRUSTED_SHA) {
    throw new Error('Default branch changed before validation; start a new run');
  }
  for (const name of contextsFor(mode)) {
    await github.rest.repos.createCommitStatus({
      ...context.repo, sha: pr.head.sha, context: name, state: 'pending',
      description: mode === 'auto' ? 'Auto HT build and correctness checks queued' : 'Single-host NPU checks queued',
      target_url: runUrl(context),
    });
  }
  core.setOutput('head_sha', pr.head.sha);
  core.setOutput('head_repo', pr.head.repo.full_name);
  core.setOutput('base_sha', branch.commit.sha);
  core.setOutput('base_ref', pr.base.ref);
}

function requireDefaultSuite(env) {
  if (env.CI_MODE !== 'default') throw new Error('Wheel builds run only the default suite');
}

async function prepareDaily({ github, context, env }) {
  requireDefaultSuite(env);
  await requireDefaultWorkflow({ github, context, env });
}

async function nightlyRetry({ github, context, core, env }) {
  const match = /^([1-9]\d*)(?:\/([1-9]\d*))?$/.exec(context.payload.inputs.retry_run_id.trim());
  if (!match) throw new Error('Expected a Nightly run ID or ID/attempt');
  const [, id, attempt = '1'] = match;
  const source = { ...context.repo, run_id: id, attempt_number: attempt };
  const { data: run } = await github.rest.actions.getWorkflowRunAttempt(source);
  if (env.GITHUB_REPOSITORY !== 'Ascend/DeepEP' || run.head_repository?.id !== context.payload.repository.id ||
      run.head_branch !== context.payload.repository.default_branch || run.status !== 'completed' ||
      !['schedule', 'workflow_dispatch'].includes(run.event) ||
      env.GITHUB_WORKFLOW_REF !== `${env.GITHUB_REPOSITORY}/${run.path}@${context.ref}`) {
    throw new Error('Expected a completed Nightly run on the upstream default branch');
  }
  // A manual build with the image SDK also archives a wheel, but cannot publish it.
  const { data: { jobs } } = await github.rest.actions.listJobsForWorkflowRunAttempt(source);
  const a5 = jobs.find(job => job.name === 'a5');
  const steps = jobs.find(job => job.name === 'summarize')?.steps ?? [];
  const prepare = steps.find(step => step.name === 'Prepare optional OBS uploads');
  const upload = steps.find(step => step.name === 'Upload the verified wheel to staging and nightly');
  const failures = ['failure', 'cancelled', 'timed_out'];
  const setupFailed = failures.includes(prepare?.conclusion) && upload?.conclusion === 'skipped';
  const uploadFailed = failures.includes(upload?.conclusion);
  if (a5?.conclusion !== 'success' || (!setupFailed && !uploadFailed)) {
    throw new Error('Expected a successful A5 job and a failed, cancelled or timed-out OBS setup or upload');
  }
  // A rerun can fail during OBS setup before it checks the default branch head.
  if (setupFailed && attempt !== '1') {
    const { data: branch } = await github.rest.repos.getBranch({ ...context.repo, branch: run.head_branch });
    if (branch.name !== run.head_branch || branch.commit?.sha !== run.head_sha) {
      throw new Error('The original rerun must still match the default branch head');
    }
  }
  core.info(`Retrying OBS for Nightly ${id}/${attempt} at ${run.head_sha}`);
  core.setOutput('run_id', id);
  core.setOutput('pattern', `deepep-${id}-${attempt}-default-*`);
  return {
    GITHUB_RUN_ID: id, GITHUB_RUN_ATTEMPT: attempt, CI_A5_RESULT: a5.conclusion,
    CI_HEAD_SHA: run.head_sha, CI_BASE_SHA: run.head_sha, CI_TRUSTED_SHA: run.head_sha,
  };
}

async function requireDefaultWorkflow({ github, context, env }) {
  // Scheduled runs have no manual requester. Keep the access check for manual runs and reruns.
  if (context.eventName !== 'schedule' || env.GITHUB_RUN_ATTEMPT !== '1') {
    const actor = env.CI_TRIGGERING_ACTOR || context.actor;
    await requireTriggerAccess(github, context.repo, actor, 'write');
  }
  const { data: repo } = await github.rest.repos.get(context.repo);
  if (context.ref !== `refs/heads/${repo.default_branch}`) throw new Error('Run the workflow on the default branch');
  if (!/^[0-9a-f]{40}$/.test(context.sha) || context.sha !== env.CI_TRUSTED_SHA) {
    throw new Error('Default branch source must match the workflow revision');
  }
}

async function prepareRelease({ github, context, env }) {
  if (context.eventName !== 'workflow_dispatch') throw new Error('Release wheel builds require manual dispatch');
  requireDefaultSuite(env);
  await requireDefaultWorkflow({ github, context, env });
  const branch = context.payload.inputs?.branch;
  if (typeof branch !== 'string' || !branch || branch.trim() !== branch || branch.startsWith('refs/')) {
    throw new Error('Enter a branch name without the refs/heads/ prefix');
  }
  // Resolve once in this repository. A renamed branch can redirect to a different name.
  const { data } = await github.rest.repos.getBranch({ ...context.repo, branch });
  if (data.name !== branch || !/^[0-9a-f]{40}$/.test(data.commit?.sha)) {
    throw new Error('Expected the exact target branch and its commit SHA');
  }
  return data.commit.sha;
}

// Each workflow serializes its own builds. Count only diagnostics from the same channel.
async function nextWheelBuild({ github, context, now = new Date() }, channel) {
  const day = new Intl.DateTimeFormat('sv-SE', { timeZone: 'Asia/Shanghai' }).format(now).replaceAll('-', '');
  const repo = context.payload.repository;
  if (!repo?.id || !repo.default_branch) throw new Error('Missing repository identity');
  const pages = github.paginate.iterator(github.rest.actions.listArtifactsForRepo, {
    ...context.repo, per_page: 100,
  });
  let highest = 0;
  for await (const { data } of pages) {
    for (const { name, workflow_run: run } of data) {
      if (run?.head_repository_id !== repo.id || run.head_branch !== repo.default_branch) continue;
      const match = /^deepep-(\d+)-\d+-(default|release)-(\d{8})-([1-9]\d*)$/.exec(name);
      if (match && match[1] === String(run.id) && match[2] === channel && match[3] === day) {
        highest = Math.max(highest, Number(match[4]));
      }
    }
  }
  if (!Number.isSafeInteger(highest + 1)) throw new Error('Invalid wheel build number');
  return `${day}-${highest + 1}`;
}

function stageResults(mode, report, verified, invalid) {
  const stages = report ? expectedStages(report.world, report.mode) : [];
  const completed = new Map(report?.stages.map(stage => [stage.name, stage.status]));
  return checksFor(mode).groups.map(([name, pattern]) => {
    const required = stages.filter(stage => pattern.test(stage));
    const failed = required.find(stage => completed.get(stage) === 'failure' || invalid.has(stage));
    const count = required.filter(stage => verified.has(stage)).length;
    const success = required.length > 0 && count === required.length;
    let description = 'No verified NPU result';
    if (success) description = `${count}/${required.length} stages passed`;
    else if (failed) description = invalid.get(failed) || `Failed at ${failed}`;
    else if (report) description = `${count}/${required.length} stages verified`;
    return {
      context: name, state: success ? 'success' : 'failure', description: description.slice(0, 140),
      count, total: required.length, failed, invalid: invalid.has(failed),
    };
  });
}

async function summarizeRun({ core, env, title, checkRevision }) {
  let state = 'failure';
  let selectionFailed = false;
  let description;
  let report;
  const verified = new Set();
  const invalid = new Map();
  try {
    if (env.CI_DOWNLOAD_RESULT !== 'success') throw new Error('NPU artifact download did not succeed');
    const directory = `${env.GITHUB_WORKSPACE}/reports`;
    if (!fs.existsSync(`${directory}/result.json`)) {
      if (env.CI_PR === '' && fs.existsSync(`${directory}/daily-cann.log`)) {
        throw new Error('Missing result.json. Check daily-cann.log in the diagnostic artifact.');
      }
      if (env.CI_RETRY) throw new Error('Missing original Nightly reports. Check the attempt and 7-day artifact retention');
      throw new Error('Missing report for this attempt. Re-run all jobs');
    }
    const candidate = readReport(`${directory}/result.json`);
    validateProgress(candidate, env);
    report = candidate;
    if (checkRevision) await checkRevision();
    const completed = new Map(report.stages.map(stage => [stage.name, stage.status]));
    if (completed.get('environment') === 'success') verified.add('environment');
    if (completed.get('package') === 'success') {
      await validateArtifacts(directory, report);
      verified.add('package');
      for (const check of expectedStages(report.world, report.mode).slice(2)) {
        if (completed.get(check) !== 'success') continue;
        try {
          if (check === 'megamoe') validateMegaMoE(directory, report);
          else validateRanks(directory, report, check);
          verified.add(check);
        } catch (error) {
          invalid.set(check, error.message);
        }
      }
    }
    if (invalid.size) throw new Error([...invalid.values()].join('; '));
    if (env.CI_A5_RESULT !== 'success' || report.status !== 'success') {
      const failed = report.stages.filter(stage => stage.status === 'failure').map(stage => stage.name);
      if (failed.length) throw new Error(`NPU failed at ${failed.join(', ')}`);
      if (report.device_selection_failed === true && verified.has('package') && report.world === 2 &&
          report.mode !== 'auto') {
        selectionFailed = true;
        throw new Error('NPU selection failed: need two OK or WARNING devices in one CPU locality');
      }
      throw new Error('NPU job did not succeed');
    }
    validateReport(report, env);
    state = 'success';
    description = report.mode === 'auto'
      ? `Auto HT EP${report.world}: package, dispatch and combine passed`
      : `Default suite EP${report.world}: package, Mesh PCIe, Global Clos and MegaMoE passed`;
  } catch (error) {
    description = error.message;
    core.setFailed(description);
  }
  const stages = stageResults(env.CI_MODE, report, verified, invalid);
  await core.summary.addHeading(title).addRaw(`${state}: ${description}`, true).addTable([
    ['Check', 'Result', 'Details'],
    ...stages.map(result => [result.context, result.state, result.description]),
  ]).write();
  return { state, description, stages, world: report?.world, selectionFailed };
}

function resultComment(context, env, { state, stages, world, selectionFailed }, stale) {
  const sha = env.CI_HEAD_SHA;
  const attempt = env.GITHUB_RUN_ATTEMPT;
  const commit = `${context.serverUrl}/${context.repo.owner}/${context.repo.repo}/commit/${sha}`;
  let title = state === 'success' ? '✅ 通过' : '❌ 未通过';
  if (stale) title = '⚠️ 已过期';
  else if (env.CI_A5_RESULT === 'cancelled') title = '⚠️ 已取消';
  const lines = [
    `### NPU CI ${title} · \`${env.CI_MODE}\`${world ? ` · EP${world}` : ''}`,
    `测试提交 [\`${sha.slice(0, 12)}\`](${commit}) · [运行日志 · 第 ${attempt} 次尝试](${runUrl(context)}/attempts/${attempt})`,
    '',
  ];
  if (stale) return lines.concat('PR 或目标分支已变化，本次结果不适用于最新版本。').join('\n');
  if (env.CI_DOWNLOAD_RESULT !== 'success') return lines.concat('NPU 报告下载失败，请查看运行日志。').join('\n');
  if (!world) return lines.concat('未取得可验证的 NPU 报告，请查看运行日志。').join('\n');
  if (selectionFailed) lines.push('选卡失败，未找到符合要求的两张 NPU。', '');
  else if (state === 'failure' && env.CI_A5_RESULT !== 'cancelled' && !stages.some(stage => stage.failed)) {
    lines.push('设备任务或报告校验未通过，请查看运行日志。', '');
  }

  // Use trusted stage names only. Report errors may contain arbitrary PR-controlled text.
  lines.push('| 检查项 | 已通过 | 结果 |', '| --- | ---: | --- |');
  for (const stage of stages) {
    let outcome = stage.state === 'success' ? '✅ 通过' : '⚪ 未验证';
    if (stage.failed) outcome = `❌ ${stage.invalid ? '报告校验失败' : '失败'} \`${stage.failed}\``;
    lines.push(`| ${stage.context} | ${stage.count}/${stage.total} | ${outcome} |`);
  }
  return lines.join('\n');
}

async function finalize({ github, context, core, env }) {
  const { pull_number, mode } = request(env);
  let stale = false;
  const result = await summarizeRun({
    core, env, title: 'DeepEP single-host NPU CI',
    checkRevision: async () => {
      const { data: pr } = await github.rest.pulls.get({ ...context.repo, pull_number });
      if (pr.state !== 'open' || pr.draft || pr.head.sha !== env.CI_HEAD_SHA || pr.base.ref !== env.CI_BASE_REF) {
        stale = true;
        throw new Error('PR changed during CI; run again after updating the PR');
      }
      const { data: base } = await github.rest.repos.getBranch({ ...context.repo, branch: env.CI_BASE_REF });
      if (base.commit.sha !== env.CI_BASE_SHA) {
        stale = true;
        throw new Error('Base changed during CI; update the PR and run again');
      }
    },
  });
  const { state, description, stages } = result;
  const { gate } = checksFor(mode);
  // Publish the aggregate after all diagnostics are recorded.
  for (const status of [...stages, { context: gate, state, description: description.slice(0, 140) }]) {
    await github.rest.repos.createCommitStatus({
      ...context.repo, sha: env.CI_HEAD_SHA, target_url: runUrl(context),
      context: status.context, state: status.state, description: status.description,
    });
  }
  try {
    const body = resultComment(context, env, result, stale);
    await github.rest.issues.createComment({ ...context.repo, issue_number: pull_number, body });
  } catch (error) {
    core.warning(`Could not post NPU CI comment on PR #${pull_number}${error.status ? ` (HTTP ${error.status})` : ''}`);
  }
}

function nightlyRunnerLocation(nodePath = process.execPath) {
  // GitHub runs JavaScript actions with <runner>/externals/node*/bin/node.
  // Read only the public provisioner fields shown in "Set up job".
  try {
    const file = path.resolve(path.dirname(nodePath), '../../../.setup_info');
    const groups = JSON.parse(fs.readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
    const info = groups.find(item => (item?.group ?? item?.Group) === 'Runner Image Provisioner');
    const detail = info?.detail ?? info?.Detail ?? '';
    const cloud = detail.match(/^Cloud: ([A-Za-z0-9-]+)$/m)?.[1];
    const region = detail.match(/^Region: ([A-Za-z0-9-]+)$/m)?.[1];
    if (cloud && region) return `${cloud}/${region}`;
  } catch {
    // Runner metadata is optional and must never prevent a Nightly upload.
  }
  return 'unknown';
}

async function finalizeDaily({ core, env }) {
  requireDefaultSuite(env);
  const location = nightlyRunnerLocation();
  core.setOutput('runner_location', location);
  // Validate the archived reports against their original run, using the current trusted CI code.
  if (env.CI_RETRY) env = { ...env, ...JSON.parse(env.CI_RETRY) };
  await summarizeRun({ core, env, title: `DeepEP Nightly CI · summarize runner: ${location}` });
}

async function finalizeRelease({ core, env }) {
  requireDefaultSuite(env);
  await summarizeRun({ core, env, title: `DeepEP Release Wheel · ${env.CI_HEAD_SHA}` });
}

module.exports = {
  markPending, dispatchFromComment, prepare, finalize,
  prepareDaily, nightlyRetry, nightlyRunnerLocation, finalizeDaily, prepareRelease, finalizeRelease,
  nextNightlyBuild: args => nextWheelBuild(args, 'default'),
  nextReleaseBuild: args => nextWheelBuild(args, 'release'),
  request, validateReport, validateArtifacts, expectedStages,
};
