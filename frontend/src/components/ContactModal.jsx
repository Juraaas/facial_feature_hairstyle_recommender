import { useState, useEffect, useRef } from 'react'
import { createPortal } from 'react-dom'
import { useTranslation } from 'react-i18next'
import { Turnstile } from '@marsidev/react-turnstile'
import { X, Check } from 'lucide-react'
import { supabase } from '../lib/supabase'
import { useDarkMode } from '../hooks/useDarkMode'
import { sendContact, parseError } from '../api/client'

const SITE_KEY = import.meta.env.VITE_TURNSTILE_SITE_KEY
const EMAIL_RE = /^[^@\s<>"',;:]+@[^@\s<>"',;:]+\.[^@\s<>"',;:]{2,}$/

const CATEGORIES = [
  ['general', 'Pytanie ogólne', 'General question'],
  ['partnership', 'Współpraca / salon fryzjerski', 'Partnership / hair salon'],
  ['technical', 'Problem techniczny', 'Technical problem'],
  ['billing', 'Płatności i kredyty', 'Payments and credits'],
  ['other', 'Inne', 'Other'],
]

export function ContactModal({ onClose, defaultCategory = 'general' }) {
  const { i18n } = useTranslation()
  const pl = i18n.language?.startsWith('pl')
  const [dark] = useDarkMode()

  const [name, setName] = useState('')
  const [email, setEmail] = useState('')
  const [category, setCategory] = useState(defaultCategory)
  const [message, setMessage] = useState('')
  const [trap, setTrap] = useState('')             
  const [captchaToken, setCaptchaToken] = useState(null)
  const [sending, setSending] = useState(false)
  const [error, setError] = useState(null)
  const [done, setDone] = useState(false)
  const captchaRef = useRef(null)

  useEffect(() => {
    supabase.auth.getSession().then(({ data }) => {
      const m = data.session?.user?.email
      if (m) setEmail(prev => prev || m)
    })
  }, [])

  useEffect(() => {
    const onKey = e => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    const prev = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => { window.removeEventListener('keydown', onKey); document.body.style.overflow = prev }
  }, [onClose])

  const emailOk = EMAIL_RE.test(email.trim())
  const msgLen = message.trim().length
  const captchaOk = !SITE_KEY || !!captchaToken
  const canSend = emailOk && msgLen >= 10 && captchaOk && !sending

  async function submit(e) {
    e.preventDefault()
    if (!canSend) return
    setSending(true); setError(null)
    try {
      await sendContact({
        name: name.trim(), email: email.trim(), category, message: message.trim(),
        website: trap, turnstile_token: captchaToken || '', lang: pl ? 'pl' : 'en',
      })
      setDone(true)
    } catch (err) {
      const code = parseError(err).code
      const msgs = {
        CAPTCHA_FAILED: pl ? 'Weryfikacja antybotowa nie powiodła się. Spróbuj ponownie.' : 'Bot verification failed. Please try again.',
        RATE_LIMITED: pl ? 'Zbyt wiele wiadomości. Spróbuj za kilka minut.' : 'Too many messages. Please try again in a few minutes.',
        CAPACITY_REACHED: pl ? 'Formularz jest chwilowo niedostępny. Napisz bezpośrednio na contact@stylizzer.app.' : 'The form is temporarily unavailable. Please write to contact@stylizzer.app directly.',
        MAIL_FAILED: pl ? 'Nie udało się wysłać wiadomości. Spróbuj ponownie albo napisz na contact@stylizzer.app.' : 'The message could not be sent. Try again or write to contact@stylizzer.app.',
        INVALID_INPUT: pl ? 'Sprawdź treść wiadomości i adres e-mail.' : 'Please check your message and email address.',
        SERVER_UNAVAILABLE: pl ? 'Serwer jest chwilowo niedostępny. Spróbuj za minutę.' : 'The server is temporarily unavailable. Try again in a minute.',
        CAPTCHA_UNAVAILABLE: pl ? 'Weryfikacja jest chwilowo niedostępna. Spróbuj za chwilę albo napisz na contact@stylizzer.app.' : 'Verification is temporarily unavailable. Try again shortly or write to contact@stylizzer.app.',
      }
      setError(msgs[code] ?? (pl ? 'Nie udało się wysłać wiadomości.' : 'Could not send the message.'))
    } finally {
      setSending(false)
      setCaptchaToken(null)
      captchaRef.current?.reset()
    }
  }

  const field = {
    width: '100%', padding: '10px 12px', border: '1px solid var(--border)', borderRadius: 'var(--radius-md)',
    background: 'var(--surface-2)', color: 'var(--text)', fontSize: 13, fontFamily: 'var(--font-body)', outline: 'none',
  }
  const label = { fontSize: 11, color: 'var(--text-muted)', display: 'block', marginBottom: 4, textAlign: 'left' }

  return createPortal(
    <div data-theme={dark ? 'dark' : 'light'} onClick={onClose} style={{
      position: 'fixed', inset: 0, zIndex: 700, background: 'rgba(15,15,14,.55)', color: 'var(--text)',
      display: 'flex', alignItems: 'center', justifyContent: 'center', padding: 16, overflowY: 'auto',
    }}>
      <div role="dialog" aria-modal="true" onClick={e => e.stopPropagation()} style={{
        position: 'relative', width: '100%', maxWidth: 460, maxHeight: '92vh', overflowY: 'auto',
        background: 'var(--bg)', border: '1px solid var(--border)', borderRadius: 16, padding: '26px 22px 22px',
        textAlign: 'left',
      }}>
        <button type="button" onClick={onClose} aria-label="close" style={{
          position: 'absolute', top: 12, right: 12, background: 'none', border: 'none', cursor: 'pointer',
          color: 'var(--text-hint)', display: 'flex', padding: 6,
        }}><X size={18} strokeWidth={1.5} /></button>

        {done ? (
          <div style={{ textAlign: 'center', padding: '12px 0 4px' }}>
            <div style={{
              width: 44, height: 44, borderRadius: '50%', margin: '0 auto 14px', background: '#f0faf4',
              border: '1.5px solid #2d8f4e', display: 'flex', alignItems: 'center', justifyContent: 'center',
            }}><Check size={20} color="#2d8f4e" strokeWidth={2} /></div>
            <h2 style={{ fontFamily: 'var(--font-display)', fontSize: 18, fontWeight: 500, color: 'var(--text)', margin: '0 0 8px' }}>
              {pl ? 'Wiadomość wysłana' : 'Message sent'}
            </h2>
            <p style={{ fontSize: 13, color: 'var(--text-muted)', fontWeight: 300, lineHeight: 1.6, marginBottom: 18 }}>
              {pl ? `Dziękujemy. Odpowiemy na adres ${email.trim()}.` : `Thank you. We will reply to ${email.trim()}.`}
            </p>
            <button className="analyse-btn" onClick={onClose} style={{ maxWidth: 200, margin: '0 auto' }}>
              {pl ? 'Zamknij' : 'Close'}
            </button>
          </div>
        ) : (
          <form onSubmit={submit} noValidate>
            <h2 style={{ fontFamily: 'var(--font-display)', fontSize: 20, fontWeight: 500, color: 'var(--text)', margin: '0 28px 4px 0' }}>
              {pl ? 'Napisz do nas' : 'Contact us'}
            </h2>
            <p style={{ fontSize: 13, color: 'var(--text-muted)', fontWeight: 300, lineHeight: 1.6, margin: '0 0 18px' }}>
              {pl ? 'Pytanie, uwagi albo propozycja współpracy? Odpowiadamy zwykle w ciągu kilku dni roboczych.'
                  : 'A question, feedback or a partnership idea? We usually reply within a few business days.'}
            </p>

            <label style={label} htmlFor="ct-name">{pl ? 'Imię (opcjonalnie)' : 'Name (optional)'}</label>
            <input id="ct-name" value={name} onChange={e => setName(e.target.value)} maxLength={80}
              autoComplete="name" style={{ ...field, marginBottom: 12 }} />

            <label style={label} htmlFor="ct-email">{pl ? 'Adres e-mail' : 'Email address'}</label>
            <input id="ct-email" type="email" value={email} onChange={e => setEmail(e.target.value)} maxLength={254}
              autoComplete="email" style={{ ...field, marginBottom: 12 }} />

            <label style={label} htmlFor="ct-cat">{pl ? 'Temat' : 'Topic'}</label>
            <select id="ct-cat" value={category} onChange={e => setCategory(e.target.value)}
              style={{ ...field, marginBottom: 12 }}>
              {CATEGORIES.map(([id, plL, enL]) => (
                <option key={id} value={id} style={{ background: 'var(--surface)', color: 'var(--text)' }}>
                  {pl ? plL : enL}
                </option>
              ))}
            </select>

            <label style={label} htmlFor="ct-msg">{pl ? 'Wiadomość (min. 10 znaków)' : 'Message (min. 10 characters)'}</label>
            <textarea id="ct-msg" value={message} onChange={e => setMessage(e.target.value)} rows={6} maxLength={3000}
              style={{ ...field, resize: 'none', lineHeight: 1.5 }} />
            <p style={{ fontSize: 10, color: 'var(--text-hint)', textAlign: 'right', margin: '4px 0 12px', fontFamily: 'var(--font-mono)' }}>
              {message.length}/3000
            </p>

            {/* bot trap */}
            <div aria-hidden="true" style={{ position: 'absolute', left: '-9999px', width: 1, height: 1, overflow: 'hidden' }}>
              <label>Leave empty
                <input type="text" name="hp_field" tabIndex={-1} autoComplete="off" value={trap}
                  onChange={e => setTrap(e.target.value)} />
              </label>
            </div>

            {SITE_KEY && (
              <div style={{ display: 'flex', justifyContent: 'center', marginBottom: 12 }}>
                <Turnstile ref={captchaRef} siteKey={SITE_KEY} onSuccess={setCaptchaToken}
                  onExpire={() => setCaptchaToken(null)} onError={() => setCaptchaToken(null)}
                  options={{ theme: 'auto' }} />
              </div>
            )}

            {error && (
              <p style={{
                fontSize: 12, color: '#c0392b', marginBottom: 12, padding: '8px 10px',
                background: '#fef4f2', borderRadius: 'var(--radius-sm)', border: '1px solid #f5c6bc',
              }}>{error}</p>
            )}

            <button type="submit" className="analyse-btn" disabled={!canSend} style={{ opacity: canSend ? 1 : 0.5 }}>
              {sending ? (pl ? 'Wysyłanie…' : 'Sending…') : (pl ? 'Wyślij wiadomość' : 'Send message')}
            </button>

            {/* TODO prawnik: finalna klauzula informacyjna (art. 13 RODO) */}
            <p style={{ fontSize: 10, color: 'var(--text-hint)', lineHeight: 1.6, margin: '12px 0 0', textAlign: 'center' }}>
              {pl ? 'Dane z formularza (adres e-mail i treść wiadomości) przetwarzamy wyłącznie w celu odpowiedzi. Szczegóły w '
                  : 'We process the form data (email address and message) only to reply to you. Details in the '}
              <a href="/privacy" target="_blank" rel="noopener noreferrer" style={{ color: 'var(--text-muted)' }}>
                {pl ? 'Polityce Prywatności' : 'Privacy Policy'}
              </a>.
            </p>
          </form>
        )}
      </div>
    </div>,
    document.body
  )
}