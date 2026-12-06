const VERSION = '3'
const CATEGORIES = {
  general: 'Pytanie ogólne',
  partnership: 'Współpraca / salon fryzjerski',
  technical: 'Problem techniczny',
  billing: 'Płatności i kredyty',
  other: 'Inne',
}
const EMAIL_RE = /^[^@\s<>"',;:]+@[^@\s<>"',;:]+\.[^@\s<>"',;:]{2,}$/
const CTRL_RE = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')

const hits = new Map()
function limited(ip) {
  const now = Date.now()
  const recent = (hits.get(ip) || []).filter(t => now - t < 3600_000)
  if (recent.length >= 5) { hits.set(ip, recent); return true }
  recent.push(now)
  hits.set(ip, recent)
  if (hits.size > 500) hits.clear()
  return false
}

const fail = (res, status, code, extra = {}) => res.status(status).json({ code, message: code, ...extra })

export default async function handler(req, res) {
  res.setHeader('Cache-Control', 'no-store')
  res.setHeader('X-Contact-Version', VERSION)
  if (req.method !== 'POST') { res.setHeader('Allow', 'POST'); return fail(res, 405, 'METHOD_NOT_ALLOWED') }

  const ip = String(req.headers['x-real-ip'] || req.headers['x-forwarded-for'] || '').split(',')[0].trim() || 'unknown'

  let b = req.body
  if (typeof b === 'string') { try { b = JSON.parse(b) } catch { b = null } }
  if (!b || typeof b !== 'object') return fail(res, 400, 'INVALID_INPUT')

  if (String(b.website || '').trim()) return res.status(200).json({ ok: true })

  const name = String(b.name || '').replace(CTRL_RE, '').trim().slice(0, 80)
  const email = String(b.email || '').trim().slice(0, 254)
  const message = String(b.message || '').replace(CTRL_RE, '').trim()
  const category = CATEGORIES[b.category] ? b.category : null
  const lang = b.lang === 'en' ? 'en' : 'pl'
  if (!EMAIL_RE.test(email) || message.length < 10 || message.length > 3000 || !category) {
    return fail(res, 422, 'INVALID_INPUT')
  }
  if (limited(ip)) return fail(res, 429, 'RATE_LIMITED')

  const secret = (process.env.TURNSTILE_SECRET_KEY || '').trim()
  if (!secret && process.env.VERCEL_ENV === 'production') {
    console.error('TURNSTILE_SECRET_MISSING in production')
    return fail(res, 503, 'CAPTCHA_UNAVAILABLE')
  }
  if (secret) {
    const token = String(b.turnstile_token || '').trim()
    if (!token) {
      console.warn('TURNSTILE_NO_TOKEN')
      return fail(res, 400, 'CAPTCHA_FAILED', { cf: ['no-token-sent'] })
    }
    try {
      const r = await fetch('https://challenges.cloudflare.com/turnstile/v0/siteverify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        body: new URLSearchParams({ secret, response: token }),
        signal: AbortSignal.timeout(4000),
      })
      const data = await r.json()
      if (!data.success) {
        const codes = data['error-codes'] || []
        console.warn('TURNSTILE_REJECTED', JSON.stringify(codes), 'hostname', data.hostname || '-', 'secret_len', secret.length)
        return fail(res, 400, 'CAPTCHA_FAILED', { cf: codes })
      }
    } catch (e) {
      console.error('TURNSTILE_UNREACHABLE', e?.name)
      return fail(res, 503, 'CAPTCHA_UNAVAILABLE')
    }
  }

  const key = (process.env.RESEND_API_KEY || '').trim()
  if (!key) { console.error('CONTACT_NOT_CONFIGURED: RESEND_API_KEY is missing'); return fail(res, 502, 'MAIL_FAILED') }

  const label = CATEGORIES[category]
  const header = `Od: ${name || '-'} <${email}>\nKategoria: ${label}\nJęzyk: ${lang}\n`
  const payload = {
    from: process.env.CONTACT_FROM || 'Stylizzer <noreply@mail.stylizzer.app>',
    to: [process.env.CONTACT_TO || 'contact@stylizzer.app'],
    reply_to: email,                                         
    subject: `[Stylizzer kontakt] ${label}`,
    text: `${header}\n${message}\n`,
    html: '<div style="font-family:Arial,sans-serif;font-size:14px;line-height:1.6;color:#222;">'
        + `<p style="color:#666;font-size:12px;white-space:pre-line;">${esc(header)}</p>`
        + `<div style="white-space:pre-wrap;">${esc(message)}</div></div>`,
  }
  try {
    const r = await fetch('https://api.resend.com/emails', {
      method: 'POST',
      headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(4000),
    })
    if (!r.ok) {
      console.error('CONTACT_SEND_FAILED', r.status, (await r.text()).slice(0, 200))
      return fail(res, 502, 'MAIL_FAILED')
    }
  } catch (e) {
    console.error('CONTACT_SEND_FAILED network', e?.name)
    return fail(res, 502, 'MAIL_FAILED')
  }

  console.log('CONTACT_SENT', category, message.length) 
  return res.status(200).json({ ok: true })
}