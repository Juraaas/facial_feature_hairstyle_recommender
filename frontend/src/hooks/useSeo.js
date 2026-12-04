import { useEffect } from 'react'

const ORIGIN = 'https://stylizzer.app'

function headEl(tag, attr, value) {
  let el = document.head.querySelector(`${tag}[${attr}="${value}"]`)
  if (!el) {
    el = document.createElement(tag)
    el.setAttribute(attr, value)
    document.head.appendChild(el)
  }
  return el
}

export function useSeo({ title, description, path, noindex = false }) {
  useEffect(() => {
    if (title) document.title = title
    if (description) headEl('meta', 'name', 'description').setAttribute('content', description)
    headEl('link', 'rel', 'canonical').setAttribute('href', ORIGIN + path)
    const robots = document.head.querySelector('meta[name="robots"]')
    if (noindex) headEl('meta', 'name', 'robots').setAttribute('content', 'noindex, nofollow')
    else if (robots) robots.remove()
  }, [title, description, path, noindex])
}