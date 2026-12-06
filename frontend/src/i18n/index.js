import i18n from 'i18next'
import { initReactI18next } from 'react-i18next'
import en from './en'
import pl from './pl'

i18n.use(initReactI18next).init({
  resources: {
    en: { translation: en },
    pl: { translation: pl },
  },
  lng: localStorage.getItem('lang') || 'pl',
  fallbackLng: 'en',
  interpolation: { escapeValue: false },
})

const setHtmlLang = lng => { document.documentElement.lang = lng?.startsWith('pl') ? 'pl' : 'en' }
setHtmlLang(i18n.language)
i18n.on('languageChanged', setHtmlLang)

export default i18n