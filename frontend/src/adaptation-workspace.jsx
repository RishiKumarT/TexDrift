import React, { useEffect, useState } from 'react'

const root = '/api/v1/adaptation'
const titles = {
  RETAIN_MODEL: 'Retain model', COLLECT_LABELS: 'Collect labels',
  RECALIBRATE_CONFIDENCE: 'Recalibrate confidence', FINE_TUNE: 'Fine-tune', FULL_RETRAIN: 'Full retrain',
}
const percent = n => n == null ? 'Unavailable' : (100 * n).toFixed(1) + '%'
const units = { gpu_minutes: 'GPU min', cpu_minutes: 'CPU min', labels: 'labels' }
const costs = values => values ? Object.entries(units).map(([key, unit]) => Number(values[key].toFixed(2)) + ' ' + unit).join(' / ') : 'Unknown'

export function AdaptationWorkspace({ request }) {
  const [sessions, setSessions] = useState([])
  const [policy, setPolicy] = useState(null)
  const [budget, setBudget] = useState(null)
  const [history, setHistory] = useState([])
  const [session, setSession] = useState('')
  const [decision, setDecision] = useState(null)
  const [job, setJob] = useState(null)
  const [research, setResearch] = useState(null)
  const [cpu, setCpu] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [labelNotice, setLabelNotice] = useState('')

  async function load() {
    const [runs, config, capacity, decisions, researchDraft] = await Promise.all([
      request('/api/v1/replay/sessions'), request(root + '/policy'),
      request(root + '/budgets'), request(root + '/decisions'), request(root + '/research'),
    ])
    setSessions(runs.filter(row => row.reference_id && row.position > 0))
    setPolicy(config)
    setBudget(capacity)
    setHistory(decisions)
    setResearch(researchDraft)
  }
  useEffect(() => { load().catch(failure => setError(failure.message)) }, [request])
  useEffect(() => {
    let active = true
    let timer
    async function poll() {
      try {
        const value = await request(root + '/research/cpu')
        if (active) setCpu(value)
      } catch (failure) {
        if (active) setError(failure.message)
      } finally {
        if (active) timer = setTimeout(poll, 4000)
      }
    }
    poll()
    return () => { active = false; clearTimeout(timer) }
  }, [request])

  useEffect(() => {
    setJob(null)
    if (!decision?.id) return
    let cancelled = false
    request(root + '/decisions/' + decision.id + '/job')
      .then(value => { if (!cancelled) setJob(value) })
      .catch(failure => { if (!cancelled) setError(failure.message) })
    return () => { cancelled = true }
  }, [request, decision?.id])

  async function prepare() {
    setBusy(true)
    setError('')
    try {
      setJob(await request(root + '/decisions/' + decision.id + '/prepare', { method: 'POST' }))
    } catch (failure) {
      setError(failure.message)
    } finally {
      setBusy(false)
    }
  }

  async function prepareResearch() {
    setBusy(true)
    setError('')
    try {
      const job = await request(root + '/research/prepare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ authorization_id: research.authorization.authorization_id }),
      })
      setResearch({ ...research, job })
    } catch (failure) {
      setError(failure.message)
    } finally {
      setBusy(false)
    }
  }

  async function act(action) {
    setError('')
    setBusy(true)
    try {
      const value = await action()
      setDecision(value)
      await load()
    } catch (failure) {
      setError(failure.message)
    } finally {
      setBusy(false)
    }
  }

  async function releaseApprovedLabels(event) {
    event.preventDefault()
    const form = event.currentTarget
    const data = new FormData(form)
    const ids = [...new Set(data.get('samples').trim().split(/[\s,]+/))]
    setBusy(true)
    setError('')
    setLabelNotice('')
    try {
      const result = await request(root + '/labels/release', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sample_ids: ids }),
      })
      setLabelNotice(`${result.new_releases} new adaptation labels released.`)
      form.reset()
      await load()
    } catch (failure) {
      setError(failure.message)
    } finally {
      setBusy(false)
    }
  }

  return <>
    <h1>Adaptation</h1>
    {error && <p role="alert">{error}</p>}
    <section className="panel">
      <h2>Evaluate replay evidence</h2>
      {policy && <p>{policy.id} v{policy.version} · {policy.configuration.venue}</p>}
      <label>Replay <select value={session} onChange={event => setSession(event.target.value)}>
        <option value="">Select a replay</option>
        {sessions.map(row => <option key={row.id} value={row.id}>{row.id.slice(0, 8)} · {row.status} · frame {row.position}</option>)}
      </select></label>
      <button disabled={busy || !session} onClick={() => act(async () => {
        await request('/api/v1/drift/sessions/' + session + '/refresh', { method: 'POST' })
        return request(root + '/sessions/' + session + '/evaluate', { method: 'POST' })
      })}>Evaluate current frontier</button>
      {budget && <dl>
        <dt>Remaining</dt><dd>{costs(budget.remaining)}</dd>
        <dt>Used</dt><dd>{costs(budget.used)}</dd>
        <dt>Reserved by approvals</dt><dd>{costs(budget.reserved)}</dd>
        {budget.research && <><dt>Measured research use</dt><dd>{costs(budget.research.used)}</dd></>}
      </dl>}
      <details>
        <summary>Release operator-approved adaptation labels</summary>
        <form onSubmit={releaseApprovedLabels}>
          <label>Approved sample IDs <textarea name="samples" required /></label>
          <label><input type="checkbox" required /> I authorize release of these existing annotations.</label>
          <button disabled={busy}>Release labels</button>
        </form>
        {labelNotice && <p role="status">{labelNotice}</p>}
      </details>
    </section>
    {decision && <section className="panel">
      <h2>{titles[decision.selected_action]}</h2>
      <p>Frame {decision.frontier} · model v{decision.model.model_version}, generation {decision.model.deployment_generation} · {decision.stale ? 'Stale deployment' : decision.state}</p>
      <p>{decision.explanation}</p>
      <p>Approval {decision.approval ? 'recorded' : 'pending or unnecessary'} · execution {decision.execution.replaceAll('_', ' ')} · validation {decision.validation.replaceAll('_', ' ')} · deployment {decision.deployment}</p>
      <p>Released audit: {decision.evidence.audit.images} images across {decision.evidence.audit.groups} groups.
        Eligible adaptation labels: {decision.evidence.adaptation.images}.</p>
      {decision.evidence.episodes.map(episode => <p key={episode.id}>
        {episode.algorithm} · {episode.category} · confirmed at frame {episode.sequence} · {episode.signals.join(', ')}
      </p>)}
      {decision.evidence.performance && <p>
        Comparable recall {percent(decision.evidence.performance.comparable_recall)} · class-adjusted reference {percent(decision.evidence.performance.reference_expected_recall)} ·
        lower bound on recall loss {percent(decision.evidence.performance.loss_lower_bound)}. The audit measures below-reference performance.
      </p>}
      <p>At the decision frontier: {costs(decision.budget.remaining)} available.</p>
      <table><caption>Intervention eligibility and estimated resources</caption>
        <thead><tr><th>Action</th><th>Eligible</th><th>Estimate</th><th>Reason</th></tr></thead>
        <tbody>{Object.entries(decision.options).map(([key, option]) => <tr key={key}>
          <th>{titles[key]}</th><td>{option.eligible ? 'Yes' : 'No'}</td><td>{costs(option.estimate.resources)}</td>
          <td>{option.reasons.join(' ') || 'Meets current gates'}</td>
        </tr>)}</tbody>
      </table>
      {decision.state === 'recommended' && !decision.approval && !decision.stale &&
        ['FINE_TUNE', 'FULL_RETRAIN', 'RECALIBRATE_CONFIDENCE'].includes(decision.selected_action) &&
        <button disabled={busy} onClick={() => act(() => request(root + '/decisions/' + decision.id + '/approve', { method: 'POST' }))}>
          Approve recommendation and reserve estimated capacity
        </button>}
    </section>}
    {decision?.approval && ['FINE_TUNE', 'FULL_RETRAIN'].includes(decision.selected_action) && <section className="panel">
      <h2>Training package</h2>
      <p>Reserved: {costs(decision.approval.reservation)}. Preparation does not spend the reservation or start training.</p>
      {!decision.stale && (!job || job.state === 'failed') &&
        <button disabled={busy} onClick={prepare}>Prepare approved package</button>}
      {job && <><p>Job {job.id} · {job.state} · parent v{job.contract.parent.model_version},
        generation {job.contract.parent.deployment_generation} · {job.contract.released_samples.length} released images.</p>
        {job.error && <p role="alert">{job.error}</p>}
        {!decision.stale && job.state === 'ready' && <>
          <a href={root + '/jobs/' + job.id + '/package'}>Download prepared training ZIP</a>
          <p>ZIP SHA-256 <code>{job.package.sha256}</code></p>
          <p>Use the P6 Colab notebook with direct upload after training is separately authorized.</p>
        </>}
      </>}
    </section>}
    {research && <section className="panel">
      <h2>Operator-initiated research</h2>
      <p>Owner authorized preparation. The historical P5 decision remains Retain model.</p>
      {(!research.job || (research.job.state === 'failed' && !research.job.research_reservation)) &&
        <button disabled={busy} onClick={prepareResearch}>Prepare the authorized research roster</button>}
      {research.job && <>
        <p>Research job {research.job.id} · {research.job.state === 'ready' ? 'Package prepared and held' : research.job.state}.</p>
        <p>Proposed capacity {costs(research.job.contract.proposed_reservation)} · reserved {research.job.research_reservation ? 'Yes' : 'No'}.</p>
        {research.job.package && <p>Package SHA-256 <code>{research.job.package.sha256}</code></p>}
        {research.job.error && <p role="alert">{research.job.error}</p>}
        {research.job.state === 'external_execution' && <p>
          <a href={root + '/jobs/' + research.job.id + '/package'}>Training ZIP</a>{' · '}
          <a href={root + '/jobs/' + research.job.id + '/execution-receipt'}>Execution receipt</a>
        </p>}
        {research.job.research_resource_receipt && <p>
          Measured research usage {costs(research.job.research_resource_receipt.actual_resources)}.
        </p>}
        {research.job.state === 'completed' && <p>Independent validation passed. Candidate remains inactive.</p>}
        {research.job.state === 'rejected' && <p>Candidate rejected. The active deployment remains unchanged.</p>}
        {research.result?.training && <p>T4 training {research.result.training.duration_s.toFixed(1)} s
          {research.result.mlflow?.run_id && <> · MLflow run <code>{research.result.mlflow.run_id}</code></>}
        </p>}
        {research.result?.validation?.clean && <table>
          <caption>Independent promotion evidence</caption>
          <thead><tr><th>Slice</th><th>Incumbent mAP@50:95</th><th>Candidate mAP@50:95</th></tr></thead>
          <tbody>{['clean', 'shifted'].map(key => {
            const view = research.result.validation[key]
            return <tr key={key}><th>{key}</th><td>{percent(view.incumbent.overall.map50_95)}</td>
              <td>{percent(view.candidate.overall.map50_95)}</td></tr>
          })}</tbody>
        </table>}
        {research.result?.validation?.gates && <ul>
          {Object.entries(research.result.validation.gates).map(([key, ok]) =>
            <li key={key}>{key.replaceAll('_', ' ')} · {ok ? 'Pass' : 'Fail'}</li>)}
        </ul>}
      </>}
    </section>}
    {cpu && <section className="panel">
      <h2>Local CPU research training</h2>
      <p>{cpu.job ? cpu.job.state.replaceAll('_', ' ') : 'Awaiting owner-approved experiment'} · Local CPU</p>
      <p>Planning estimate 205–280 CPU seconds · Reservation limit {costs(cpu.job?.contract.proposed_reservation ?? cpu.reservation)}.</p>
      {cpu.progress && <p>Epoch {cpu.progress.epoch} of {cpu.progress.epochs}</p>}
      {cpu.job?.research_resource_receipt && <p>Measured compute {costs(cpu.job.research_resource_receipt.actual_resources)}.</p>}
      {cpu.job?.error && <p role="alert">{cpu.job.error}</p>}
      {cpu.validation?.gates && <ul>{Object.entries(cpu.validation.gates).map(([key, ok]) =>
        <li key={key}>{key.replaceAll('_', ' ')} · {ok ? 'Pass' : 'Fail'}</li>)}</ul>}
      {cpu.validation && <p>{cpu.promotion_eligible ? 'Eligible for separate promotion approval' : 'Promotion unavailable'}</p>}
    </section>}
    <section className="panel"><h2>Decision history</h2>
      {!history.length && <p>No recorded decisions.</p>}
      <ul>{history.map(row => <li key={row.id}><button disabled={busy} onClick={() => act(() => request(root + '/decisions/' + row.id))}>
        {titles[row.selected_action]} · {row.session_id.slice(0, 8)} · frame {row.frontier} · {row.approval ? 'approved' : row.state}
      </button></li>)}</ul>
    </section>
  </>
}
