import { useNavigate } from 'react-router-dom'
import { useTranslation } from 'react-i18next'
import { useState } from 'react'
import { useDarkMode } from './hooks/useDarkMode'
import { btnAccent, btnOutline, sectionH2 } from './styles/shared'
import { Camera, ScanFace, Scissors, Ruler, Waves, BarChart2, Lightbulb, ArrowRight, Mars, Venus, Mail } from 'lucide-react'
import { NavBar } from './components/NavBar'
import { ContactLink } from './components/ContactLink'
import { useSeo } from './hooks/useSeo'

const API_URL = import.meta.env.VITE_API_URL
const DEMO_CASES_MAN = [
  {
    face: 'Long face · Narrow jaw',
    face_pl: 'Długa twarz · Wąska szczęka',
    analysis: 'Side volume and fringe optically widen your face and shorten its length, creating a more balanced look.',
    analysis_pl: 'Objętość po bokach i grzywka optycznie poszerzają twarz, skracając jej długość i tworząc bardziej zbalansowany wygląd.',
    styles: ['French Crop', 'Textured Fringe', 'Wolf Cut'],
    image: `${API_URL}/images/male/french_crop.jpg`,
  },
  {
    face: 'Wide jaw · Prominent chin',
    face_pl: 'Szeroka szczęka · Wyraźna broda',
    analysis: 'Soft texture and longer styles balance a stronger jaw and prominent chin, creating a more harmonious silhouette.',
    analysis_pl: 'Miękka tekstura i dłuższe fryzury równoważą mocną szczękę i wyraźną brodę, dodając harmonii.',
    styles: ['Bro Flow', 'Curtain Bangs', 'Messy Crop'],
    image: `${API_URL}/images/male/bro_flow.jpg`,
  },
  {
    face: 'Balanced thirds · High symmetry',
    face_pl: 'Balans proporcji · Symetria',
    analysis: 'Balanced proportions give you more freedom, so clean geometric cuts and classic styles work especially well.',
    analysis_pl: 'Zbalansowane proporcje dają większą swobodę, dlatego dobrze sprawdzają się klasyczne i geometryczne cięcia.',
    styles: ['Classic Undercut', 'Comb Over', 'Modern Mullet'],
    image: `${API_URL}/images/male/classic_undercut.jpg`,
  },
]

const DEMO_CASES_WOMAN = [
  {
    face: 'Long face · Narrow jaw',
    face_pl: 'Długa twarz · Wąska szczęka',
    analysis: 'A bob, layers or curtain fringe adds width, breaks up the vertical proportions that creates a softer balance.',
    analysis_pl: 'Bob, warstwy lub grzywka dodają szerokości i przełamują pionowe proporcje twarzy, tworząc łagodny balans.',
    styles: ['French Bob', 'Curtain Fringe Medium', 'Soft Shag'],
    image: `${API_URL}/images/female/french_bob.jpg`,
  },
  {
    face: 'Wide jaw · Defined jawline',
    face_pl: 'Szeroka szczęka · Mocniejsza żuchwa',
    analysis: 'Layers and length below the chin soften the jaw and create a longer, more flowing silhouette.',
    analysis_pl: 'Warstwy i długość poniżej brody łagodzą szeroką szczękę i tworzą bardziej wydłużoną, płynną sylwetkę.',
    styles: ['Layered Medium', 'Long Bob', 'Wolf Cut'],
    image: `${API_URL}/images/female/layered_medium.jpg`,
  },
  {
    face: 'Balanced thirds · High symmetry',
    face_pl: 'Balans proporcji · Symetria',
    analysis: 'Balanced proportions give you flexibility, making soft textures, waves and structured styles easy to wear.',
    analysis_pl: 'Naturalny balans daje większą swobodę, dlatego fale, miękka tekstura i uporządkowanie sprawdzą się dobrze.',
    styles: ['Beach Waves', 'Butterfly Cut', 'Classic Updo',],
    image: `${API_URL}/images/female/beach_waves.jpg`,
  },
]

const STEPS = [
  {
    num: '1',
    icon: Camera,
    title_en: 'Upload a photo',
    title_pl: 'Wrzuć zdjęcie',
    desc_en:  'A clear, front-facing photo in good lighting is all you need.',
    desc_pl:  'Wystarczy wyraźne zdjęcie twarzy z przodu, wykonane w dobrym oświetleniu.',
  },
  {
    num: '2',
    icon: ScanFace,
    title_en: 'We analyse your facial geometry',
    title_pl: 'Analizujemy geometrię Twojej twarzy',
    desc_en:  'We measure 14 facial proportions using 478 landmark points.',
    desc_pl:  'Analizujemy 14 proporcji twarzy na podstawie 478 punktów charakterystycznych.',
  },
  {
    num: '3',
    icon: Scissors,
    title_en: 'Get personalised hairstyle recommendations',
    title_pl: 'Otrzymaj spersonalizowane rekomendacje fryzur',
    desc_en:  'Ranked by how well they suit your facial geometry.',
    desc_pl:  'Uporządkowane według dopasowania do geometrii Twojej twarzy.',
  },
]

const FEATURES = [
  { icon: Ruler, title_en: 'Facial geometry', title_pl: 'Geometria twarzy', desc_en: '14 facial ratios measured against population norms', desc_pl: '14 proporcji twarzy porównanych z normami populacyjnymi' },
  { icon: Waves, title_en: 'Hair & hairline detection',  title_pl: 'Typ i linia włosów', desc_en: 'Hair type and hairline shape detected automatically', desc_pl: 'Automatyczne rozpoznanie typu włosów i kształtu linii włosów' },
  { icon: BarChart2, title_en: 'Style scoring', title_pl: 'Ocena dopasowania', desc_en: 'Styles ranked by how well they balance and enhance your features', desc_pl: 'Fryzury oceniane pod kątem równoważenia proporcji i podkreślania Twoich rysów' },
  { icon: Lightbulb, title_en: 'Explainable recommendations', title_pl: 'Wyjaśnienie rekomendacji', desc_en: 'See why each style works with your facial features', desc_pl: 'Zobacz, dlaczego dana fryzura do Ciebie pasuje' },
]

const FAQ = [
  { q_pl: 'Ile to kosztuje?', q_en: 'How much does it cost?',
    a_pl: 'Pierwsza pełna analiza jest za darmo po założeniu konta. Kolejne analizy i podglądy AI kupujesz za kredyty w pakietach, bez subskrypcji.',
    a_en: 'Your first full analysis is free after you create an account. Further analyses and AI previews are bought with credits in packs, with no subscription.' },
  { q_pl: 'Jak dokładny jest podgląd AI?', q_en: 'How accurate is the AI preview?',
    a_pl: 'To wizualizacja wygenerowana przez AI. Pokazuje ogólny efekt, a nie dokładny wynik u fryzjera, bo wygląd zależy też od struktury i gęstości włosów. Jeśli generowanie się nie powiedzie, kredyty wracają automatycznie.',
    a_en: 'It is an AI-generated visualisation. It shows the general look, not the exact result at the hairdresser, because the outcome also depends on your hair structure and density. If generation fails, your credits are refunded automatically.' },
  { q_pl: 'Jak działa analiza?', q_en: 'How does the analysis work?',
    a_pl: 'Wykrywamy punkty twarzy, liczymy proporcje (np. długość twarzy, szerokość szczęki, podział na trzy części), a następnie dobieramy fryzury według zasad stylizacji. To rekomendacje stylistyczne, nie gwarancja efektu.',
    a_en: 'We detect facial landmarks, compute proportions (such as face length, jaw width and the split into thirds) and then match hairstyles using styling rules. These are style recommendations, not a guarantee of the result.' },
  { q_pl: 'Jakie zdjęcie jest najlepsze?', q_en: 'Which photo works best?',
    a_pl: 'Zdjęcie na wprost, w równym świetle, z całą twarzą w kadrze, bez okularów i nakrycia głowy. Wskazówki zobaczysz przed wgraniem zdjęcia.',
    a_en: 'A front-facing photo in even light, with your whole face in frame, without glasses or headwear. You will see tips before you upload.' },
  { q_pl: 'Czy mogę usunąć swoje dane?', q_en: 'Can I delete my data?',
    a_pl: 'Tak. W panelu konta pobierzesz swoje dane i usuniesz konto razem z historią analiz.',
    a_en: 'Yes. In your account panel you can download your data and delete your account together with your analysis history.' },
]

export function Landing() {
  const { i18n } = useTranslation()
  const navigate  = useNavigate()
  const pl = i18n.language === 'pl'
  useSeo({ title: pl ? 'Stylizzer: fryzura dopasowana do kształtu Twojej twarzy' : 'Stylizzer: the hairstyle that fits your face shape', description: pl ? 'Wgraj zdjęcie i sprawdź, jakie fryzury pasują do proporcji Twojej twarzy. Analiza AI, sugestie koloru włosów i podgląd fryzury na Twoim zdjęciu. Pierwsza analiza gratis.' : 'Upload a photo and see which hairstyles fit your facial proportions. AI analysis, hair colour suggestions and a preview on your own photo. First analysis free.', path: '/' })
  const [dark] = useDarkMode()

  const t = (en, plStr) => pl ? plStr : en
  const [demoGender, setDemoGender] = useState('Man')
  const demoCases = demoGender === 'Man' ? DEMO_CASES_MAN : DEMO_CASES_WOMAN

  const footerLink = {
    fontFamily: 'var(--font-body)', fontSize: 12, fontWeight: 400, lineHeight: 1.4,
    letterSpacing: 'normal', textTransform: 'none', textDecoration: 'none',
    color: 'var(--text-hint)', transition: 'color .15s',
  }
  const hoverOn  = e => { e.currentTarget.style.color = 'var(--text-muted)' }
  const hoverOff = e => { e.currentTarget.style.color = 'var(--text-hint)' }

  return (
    <div style={{minHeight: '100vh', background: 'var(--bg)', color: 'var(--text)', 
    fontFamily: 'var(--font-body)'}} data-theme={dark ? 'dark' : 'light'}>

      <NavBar variant="landing" />

      {/* ── hero ── */}
      <section style={{
        maxWidth:  780,
        margin: '0 auto',
        padding: '80px 24px 64px',
        textAlign: 'center',
      }}>
        <div style={{
          display: 'inline-block', fontSize: 11, fontFamily: 'var(--font-mono)',
          letterSpacing: '.1em', textTransform: 'uppercase', color: 'var(--accent)',
          background: 'var(--accent-soft)', padding: '4px 12px', borderRadius: 20,
          marginBottom: 24, border: '1px solid var(--accent)',
        }}>
          {t('AI-Powered · First analysis free', 'Analiza AI · Darmowa pierwsza analiza')}
        </div>

        <h1 style={{
          fontFamily: 'var(--font-display)',
          fontSize: 'clamp(32px, 5vw, 52px)',
          fontWeight: 500,
          lineHeight: 1.15,
          letterSpacing: '.01em',
          marginBottom: 20,
          color: 'var(--text)',
        }}>
          {t(
            'Find the hairstyles that fit you.',
            'Znajdź fryzurę, która naprawdę do Ciebie pasuje.'
          )}
        </h1>

        <p style={{
          fontSize: 'clamp(15px, 2vw, 18px)', color: 'var(--text-muted)',
          fontWeight: 300, lineHeight: 1.65, maxWidth: 560, margin: '0 auto 36px',
        }}>
          {t(
            'Stylizzer analyses your facial geometry and recommends hairstyles that work with your features, while also providing an preview on your photo',
            'Stylizzer analizuje geometrię Twojej twarzy i dobiera fryzury, które współgrają z Twoimi rysami, a następnie umożliwia ich podgląd na Twoim zdjęciu'
          )}
        </p>

        <div style={{ display: 'flex', gap: 12, justifyContent: 'center', flexWrap: 'wrap' }}>
          <button onClick={() => navigate('/analyse')} style={{ ...btnAccent, fontSize: 15, padding: '13px 32px' }}>
            {t('Analyse my face', 'Analizuj moją twarz ')}
            <ArrowRight size={15} strokeWidth={2} />
          </button>
          <a href="#how-it-works" style={{ ...btnOutline, fontSize: 15, padding: '13px 32px', textDecoration: 'none', scrollMarginTop: 72, }}>
            {t('See how it works', 'Zobacz działanie')}
          </a>
        </div>

        {/* trust line */}
        <p style={{ marginTop: 28, fontSize: 12, color: 'var(--text-hint)', fontFamily: 'var(--font-mono)' }}>
          {t('478 facial landmarks · 14 facial ratios · personalised results',
             '478 punktów · 14 proporcji twarzy · spersonalizowane wyniki')}
        </p>
      </section>

      {/* ── how it works ── */}
      <section id="how-it-works" style={{
        background: 'var(--surface)',
        borderTop: '1px solid var(--border)',
        borderBottom: '1px solid var(--border)',
        padding: '64px 24px',
      }}>
        <div style={{ maxWidth: 880, margin: '0 auto' }}>
          <SectionLabel text={t('How it works?', 'Jak to działa?')} />
          <h2 style={sectionH2}>
            {t('Three steps to find your best-fitting styles', 'Trzy kroki do fryzury dopasowanej do Ciebie')}
          </h2>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 24, marginTop: 40 }}>
            {STEPS.map(s => {
              const Icon = s.icon
              return (
                <div key={s.num} style={{
                  background: 'var(--bg)', borderRadius: 'var(--radius-lg)',
                  border: '1px solid var(--border)', padding: '24px 22px', textAlign: 'center',
                }}>
                  <div style={{ display: 'flex', alignItems: 'center', 
                    justifyContent: 'center', gap: 10, marginBottom: 16 }}>
                    <span style={{
                      fontFamily: 'var(--font-mono)', fontSize: 16,
                      color: 'var(--accent)', letterSpacing: '.06em',
                    }}>{s.num}</span>
                    <div style={{
                      width: 40, height: 40, borderRadius: 10, background: 'var(--accent-soft)',
                      display: 'flex', alignItems: 'center', justifyContent: 'center',
                    }}>
                      <Icon size={20} color="var(--accent)" strokeWidth={1.5} />
                    </div>
                  </div>
                  <p style={{ fontSize: 15, fontWeight: 500, marginBottom: 8, color: 'var(--text)' }}>
                    {pl ? s.title_pl : s.title_en}
                  </p>
                  <p style={{ fontSize: 13, color: 'var(--text-muted)', fontWeight: 300, lineHeight: 1.6 }}>
                    {pl ? s.desc_pl : s.desc_en}
                  </p>
                </div>
              )
            })}
          </div>
        </div>
      </section>

      {/* ── features ── */}
      <section style={{ padding: '64px 24px' }}>
        <div style={{ maxWidth: 880, margin: '0 auto' }}>
          <SectionLabel text={t('What you get?', 'Co otrzymujesz?')} />
          <h2 style={sectionH2}>
            {t('More than a style quiz', 'Więcej niż quiz')}
          </h2>
          <div style={{
            display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
            gap: 16, marginTop: 40,
          }}>
            {FEATURES.map(f => {
              const Icon = f.icon
              return (
                <div key={f.title_en} style={{
                  background: 'var(--surface)', borderRadius: 'var(--radius-lg)',
                  border: '1px solid var(--border)', padding: '20px', 
                  justifyContent: 'center', textAlign: 'center',
                }}>
                  <div style={{
                    width: 44, height: 44, borderRadius: 10, background: 'var(--accent-soft)',
                    display: 'flex', alignItems: 'center', justifyContent: 'center', margin: '0 auto 14px',
                  }}>
                    <Icon size={22} color="var(--accent)" strokeWidth={1.5} />
                  </div>
                  <p style={{ fontSize: 13, fontWeight: 500, marginBottom: 6, color: 'var(--text)' }}>
                    {pl ? f.title_pl : f.title_en}
                  </p>
                  <p style={{ fontSize: 12, color: 'var(--text-muted)', fontWeight: 300, lineHeight: 1.55 }}>
                    {pl ? f.desc_pl : f.desc_en}
                  </p>
                </div>
              )
            })}
          </div>
        </div>
      </section>

      {/* ── demo ── */}
      <section style={{
        background: 'var(--surface)', borderTop: '1px solid var(--border)',
        borderBottom: '1px solid var(--border)', padding: '64px 24px'
      }}>
        <div style={{ maxWidth: 880, margin: '0 auto', textAlign: 'center' }}>
          <SectionLabel text={t('Example results', 'Przykładowa analiza')} />
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', flexWrap: 'wrap', gap: 12, marginBottom: 8 }}>
            <h2 style={sectionH2}>
              {t('See Stylizzer in action', 'Sprawdź Stylizzer w akcji')}
            </h2>
            {/* gender toggle */}
            <div style={{ display: 'flex', gap: 6 }}>
              {['Man', 'Woman'].map(g => {
                const Icon = g === 'Man' ? Mars : Venus
                return (
                  <button
                    key={g}
                    onClick={() => setDemoGender(g)}
                    style={{
                      ...btnOutline,
                      borderColor: demoGender === g ? 'var(--accent)' : 'var(--border)',
                      color: demoGender === g ? 'var(--accent)' : 'var(--text-muted)',
                      background: demoGender === g ? 'var(--accent-soft)' : 'none',
                      display: 'inline-flex', alignItems: 'center', gap: 5
                    }}
                  >
                    <Icon size={13} strokeWidth={1.5} />
                    {g === 'Man' ? t('Men', 'Mężczyźni') : t('Women', 'Kobiety')}
                  </button>
                )
              })}
            </div>
        </div>

        <div 
        className="demo-grid"
        style={{display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 20, marginTop: 24}}>
          {demoCases.map((c, i) => (
            <div key={`${demoGender}-${i}`} style={{
              background: 'var(--bg)', borderRadius: 'var(--radius-lg)',
              border: '1px solid var(--border)', overflow: 'hidden',
              animation: 'fadeIn .3s ease',
            }}>
              {/* image */}
              <img className="card-mobile"
                src={c.image}
                alt={c.face}
                loading="lazy"
                style={{
                  width: '100%', height: 400,
                  objectFit: 'cover', objectPosition: 'top',
                  display: 'block', borderBottom: '1px solid var(--border)',
                }}
                onError={e => {
                  e.target.style.display = 'none'
                  e.target.nextSibling.style.display = 'flex'
                }}
              />
              {/* fallback */}
              <div style={{
                height: 200, background: 'var(--surface-2)',
                display: 'none', alignItems: 'center', justifyContent: 'center',
                fontSize: 48, borderBottom: '1px solid var(--border)',
              }}><Scissors size={40} color="var(--text-hint)" strokeWidth={1} />
              </div>

              <div style={{ padding: '16px' }}>
                <div style={{
                  fontSize: 10, fontFamily: 'var(--font-mono)', color: 'var(--accent)',
                  letterSpacing: '.06em', textTransform: 'uppercase', marginBottom: 8,
                }}>{pl ? c.face_pl : c.face}</div>

              <p style={{
                fontSize: 12, color: 'var(--text-muted)', fontWeight: 300,
                lineHeight: 1.6, marginBottom: 14,
                paddingLeft: 8, borderLeft: '2px solid var(--accent)',
              }}>{pl ? c.analysis_pl : c.analysis}</p>

              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, justifyContent: 'center'}}>
                {c.styles.map(s => (
                  <span key={s} style={{
                    fontSize: 10, padding: '3px 9px', borderRadius: 20,
                    background: 'var(--surface)', border: '1px solid var(--border)',
                    color: 'var(--text-muted)', letterSpacing: '.03em',
                  }}>{s}</span>
                ))}
              </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>

      {/* ── for professionals ── */}
      <section style={{ padding: '64px 24px' }}>
        <div style={{
          maxWidth: 640, margin: '0 auto', textAlign: 'center', background: 'var(--surface)',
          borderRadius: 'var(--radius-lg)', border: '1px solid var(--border)', padding: '40px 32px'
        }}>
          <Scissors size={30} color="var(--accent)" strokeWidth={1.5} />
          <h2 style={{ ...sectionH2, marginBottom: 12 }}>
            {t('For hairstylists & salons', 'Dla fryzjerów i salonów')}
          </h2>
          <p style={{
            fontSize: 14, color: 'var(--text-muted)', fontWeight: 300,
            lineHeight: 1.7, marginBottom: 24
          }}>
            {t(
              'Use Stylizzer as a consultation tool to explore data-driven hairstyle recommendations with your clients before the cut. We\'re currently in beta — contact us for early access.',
              'Używaj Stylizzer jako narzędzia konsultacyjnego, aby wspólnie z klientem sprawdzić propozycje fryzur dopasowanych do geometrii jego twarzy. Jesteśmy obecnie w fazie beta. Skontaktuj się z nami, aby uzyskać dostęp dla swojego salonu.'
            )}
          </p>
          <ContactLink
            category="partnership"
            style={{ ...btnAccent, textDecoration: 'none', display: 'inline-flex', alignItems: 'center', gap: 8 }}
          >
            <Mail size={14} strokeWidth={1.5} />
            {t('Contact us', 'Skontaktuj się')}
          </ContactLink>
        </div>
      </section>

      {/* ── FAQ ── */}
      <section style={{ padding: '64px 24px' }}>
        <div style={{ maxWidth: 720, margin: '0 auto' }}>
          <SectionLabel text={t('FAQ', 'Najczęstsze pytania')} />
          <h2 style={sectionH2}>{t('Good to know', 'Warto wiedzieć')}</h2>
          <div style={{ marginTop: 28, textAlign: 'left' }}>
            {FAQ.map(q => (
              <details key={q.q_en} style={{ borderBottom: '1px solid var(--border)', padding: '14px 2px' }}>
                <summary style={{ cursor: 'pointer', fontSize: 14, fontWeight: 500, color: 'var(--text)' }}>
                  {pl ? q.q_pl : q.q_en}
                </summary>
                <p style={{ fontSize: 13, color: 'var(--text-muted)', fontWeight: 300, lineHeight: 1.7, margin: '10px 0 0' }}>
                  {pl ? q.a_pl : q.a_en}
                </p>
              </details>
            ))}
          </div>
        </div>
      </section>

      {/* ── cta footer ── */}
      <section style={{
        background: 'var(--surface)', borderTop: '1px solid var(--border)',
        padding: '64px 24px', textAlign: 'center'}}>
        <h2 style={{ ...sectionH2, marginBottom: 12 }}>
          {t('Ready to see what suits you?', 'Sprawdź, co naprawdę Ci pasuje.')}
        </h2>
        <p style={{ fontSize: 14, color: 'var(--text-muted)', fontWeight: 300, marginBottom: 28}}>
          {t('Tailored recommendations · Saved analyses · AI preview', 'Dopasowane rekomendacje · Zapisane analizy · Podgląd AI')}
        </p>
        <button
          onClick={() => navigate('/analyse')}
          style={{ ...btnAccent, fontSize: 15, padding: '13px 36px' }}
        >
          {t('Analyse my face ', 'Analizuj moją twarz ')}
          <ArrowRight size={15} strokeWidth={2} />
        </button>
      </section>

      {/* ── footer ── */}
      <footer style={{
        borderTop: '1px solid var(--border)', padding: '20px 40px', display: 'flex',
        justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12}}>
        <span style={{ fontFamily: 'var(--font-display)', fontSize: 14, color: 'var(--text-muted)' }}>
          Stylizzer
        </span>
        {/* links */}
         <div style={{ display: 'flex', gap: 16, alignItems: 'center', flexWrap: 'wrap' }}>
          {[
            { label: pl ? 'Polityka Prywatności' : 'Privacy Policy', href: '/privacy' },
            { label: pl ? 'Regulamin' : 'Terms of Service', href: '/terms' },
          ].map(link => (
            <a key={link.href} href={link.href} style={footerLink}
              onMouseEnter={hoverOn} onMouseLeave={hoverOff}>
              {link.label}
            </a>
          ))}
          <ContactLink style={footerLink} onMouseEnter={hoverOn} onMouseLeave={hoverOff} />
        </div>
      </footer>
    </div>
  )
}

function SectionLabel({ text }) {
  return (
    <div style={{
      fontSize: 12,
      fontFamily: 'var(--font-mono)',
      letterSpacing: '.1em',
      textTransform: 'uppercase',
      color: 'var(--accent)',
      marginBottom: 10,
    }}>{text}</div>
  )
}