import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { ContactModal } from './ContactModal'

export function ContactLink({ children, style, category = 'general', ...rest }) {
  const { i18n } = useTranslation()
  const pl = i18n.language?.startsWith('pl')
  const [open, setOpen] = useState(false)
  return (
    <>
      <button type="button" {...rest} onClick={() => setOpen(true)} style={{
        background: 'none', border: 'none', padding: 0, margin: 0, cursor: 'pointer',
        fontFamily: 'inherit', fontSize: 'inherit', fontWeight: 'inherit', lineHeight: 'inherit',
        color: 'inherit', ...style,
      }}>
        {children ?? (pl ? 'Kontakt' : 'Contact')}
      </button>
      {open && <ContactModal defaultCategory={category} onClose={() => setOpen(false)} />}
    </>
  )
}