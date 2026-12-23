# resker.github.io

The site behind [initech.software](https://initech.software): a coffee cup, after the mug in *Office Space*.

- `/` is the page proper: one inline SVG, centered, sized in `vmin`, following the light or dark preference, with CSS-animated steam and no JavaScript. Its rules are in `.cursor/rules/project-goals.mdc`.
- `/gpu/` is a deliberate counterpart: the same cup in 3D, drawn with raw WebGPU and WGSL and no libraries (`cup.js` builds the geometry and runs the frame, `shaders.js` holds the shaders). It is not linked from `/`.
- `404.html` is the not-found page.

Served by GitHub Pages from `master`, behind Cloudflare. To preview locally:

```bash
python3 -m http.server 8765
```

Check changes with `npx html-validate index.html gpu/index.html 404.html` and `npx stylelint style.css gpu/style.css`. `.github/workflows/check.yml` runs both on every push, and also validates the shaders with naga. It reports only: Pages publishes `master` whatever the result.
