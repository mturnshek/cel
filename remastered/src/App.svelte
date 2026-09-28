<script lang="ts">
  import { onMount } from 'svelte';
  import { Client, type Preset, type Status } from './client';
  import { Playback } from './playback.js';
  let canvas: HTMLCanvasElement;
  let presetMenu: HTMLSelectElement;
  let client: Client;
  const clock = new Playback();
  let presets = $state<Preset[]>([]);
  let selected = $state(0);
  let parallel = $state(true);
  let ready = $state(false);
  let playing = $state(false);
  let stepping = $state(false);
  let rate = $state(60);
  let frame = $state(0);
  let error = $state('');
  let notice = $state('');
  let saving = $state(false);
  let changing = $state(false);
  let inFlight = false;
  let alive = true;
  const preset = $derived(presets[selected]);
  const displayWidth = $derived(
    Math.ceil((preset?.width ?? 180) / (preset?.stride ?? 2)) *
      (preset?.sample_scale ?? 8),
  );
  const displayHeight = $derived(
    Math.ceil((preset?.height ?? 180) / (preset?.stride ?? 2)) *
      (preset?.sample_scale ?? 8),
  );
  const availablePresets = $derived(
    presets
      .map((preset, index) => ({ preset, index }))
      .filter(({ preset }) => !parallel || !preset.ordered),
  );
  function fail(e: unknown) {
    error = String(e);
    clock.pause();
    playing = false;
    stepping = false;
  }
  function apply(s: Status) {
    frame = s.index;
  }
  async function move(delta: number) {
    if (!ready || changing || !delta) return;
    try {
      apply(await client.call<Status>('advance', { delta }));
    } catch (e) {
      fail(e);
    }
  }
  function press(source: string, direction: number) {
    if (!ready || changing || error) return;
    void move(clock.press(source, direction, performance.now()));
    playing = false;
    stepping = true;
    rate = 60;
  }
  function release(source: string) {
    clock.release(source, performance.now());
    stepping = clock.holds.size > 0;
  }
  function toggle() {
    if (!ready || changing || error) return;
    clock.toggle(performance.now());
    playing = clock.playing;
    stepping = false;
  }
  async function change(event?: Event) {
    (event?.currentTarget as HTMLElement | undefined)?.blur();
    clock.pause();
    playing = false;
    stepping = false;
    changing = true;
    notice = '';
    if (!availablePresets.some(({ index }) => index === selected)) {
      selected = availablePresets[0].index;
    }
    try {
      apply(
        await client.call<Status>('select', { preset: selected, parallel }),
      );
    } catch (e) {
      fail(e);
    } finally {
      changing = false;
    }
  }
  async function save() {
    saving = true;
    notice = '';
    try {
      const {
        blob,
        frame: at,
        key,
      } = await client.call<{ blob: Blob; frame: number; key: string }>(
        'export',
      );
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `cel-${key}-frame-${String(at).padStart(6, '0')}-${new Date().toISOString().replace(/[:.]/g, '-')}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (e) {
      notice = `Could not save image: ${e}`;
    } finally {
      saving = false;
    }
  }
  function keydown(e: KeyboardEvent) {
    if (
      (e.target as HTMLElement)?.closest('select,input,textarea') ||
      e.metaKey ||
      e.ctrlKey ||
      e.altKey
    )
      return;
    if (e.code === 'ArrowLeft' || e.code === 'ArrowRight') {
      e.preventDefault();
      if (!e.repeat) press(e.code, e.code === 'ArrowLeft' ? -1 : 1);
    } else if (e.code === 'Space') {
      e.preventDefault();
      if (!e.repeat) toggle();
    } else if (e.code === 'KeyP' && ready && !changing) {
      e.preventDefault();
      presetMenu.focus();
      presetMenu.showPicker?.();
    } else if (/^[1-9]$/.test(e.key) && ready && !changing) {
      const choice = availablePresets[Number(e.key) - 1];
      if (!choice) return;
      selected = choice.index;
      void change();
    }
  }
  function keyup(e: KeyboardEvent) {
    if (e.code === 'ArrowLeft' || e.code === 'ArrowRight') {
      e.preventDefault();
      release(e.code);
    }
  }
  function blur() {
    clock.pause();
    playing = false;
    stepping = false;
  }
  onMount(() => {
    client = new Client();
    let raf = 0;
    async function start() {
      try {
        const offscreen = canvas.transferControlToOffscreen();
        const initial = await client.call<{ presets: Preset[] } & Status>(
          'init',
          { canvas: offscreen },
          [offscreen],
        );
        if (!alive) return;
        presets = initial.presets;
        apply(initial);
        ready = true;
      } catch (e) {
        fail(e);
      }
    }
    const tick = (now: number) => {
      if (!alive) return;
      rate = Math.round(1000 / clock.interval(now));
      if (ready && !inFlight && !changing && !error) {
        const delta = clock.update(now);
        if (delta) {
          inFlight = true;
          void move(delta).finally(() => {
            inFlight = false;
          });
        }
      }
      raf = requestAnimationFrame(tick);
    };
    void start();
    raf = requestAnimationFrame(tick);
    return () => {
      alive = false;
      cancelAnimationFrame(raf);
      client.close();
    };
  });
</script>

<svelte:window
  onkeydown={keydown}
  onkeyup={keyup}
  onblur={blur}
  onpointerup={() => release('pointer')}
  onpointercancel={() => release('pointer')}
/>
<svelte:document
  onvisibilitychange={() => {
    if (document.hidden) blur();
  }}
/>
<main style:width={`${Math.max(448, displayWidth + 48)}px`}>
  <section aria-label="Cellular automaton viewer">
    <div class="settings">
      <label
        >Preset<select
          aria-label="Preset"
          bind:this={presetMenu}
          bind:value={selected}
          onchange={change}
          disabled={!ready || changing}
        >
          {#each availablePresets as { preset: p, index } (p.key)}
            <option value={index}>{p.name}</option>
          {/each}
          {#if !ready}<option value={0}>Snowflakes flashing</option>{/if}
        </select></label
      >
      <label class="engine-label"
        >Engine<select
          aria-label="Engine"
          bind:value={parallel}
          onchange={change}
          disabled={!ready || changing}
        >
          <option value={true}>GPU</option><option value={false}>CPU</option>
        </select></label
      >
    </div>
    <div
      class="field"
      style:width={`${displayWidth}px`}
      style:height={`${displayHeight}px`}
    >
      <canvas
        bind:this={canvas}
        width="720"
        height="720"
        aria-label="Current cellular automaton step"
      ></canvas>
      {#if error}<div class="error" role="alert">
          <strong>The viewer couldn’t start or continue.</strong>
          <p>{error}</p>
          <p>
            Use a browser with WebGPU enabled, such as current Chrome, and
            reload this page.
          </p>
          <button onclick={() => location.reload()}>Reload viewer</button>
        </div>{/if}
    </div>
    <footer>
      <div class="frame">
        <span class="frame-number"
          >Step <output>{frame.toLocaleString()}</output></span
        ><small
          >{playing
            ? 'Playing · 60 fps'
            : stepping
              ? `Stepping · ${rate} fps`
              : 'Paused'}</small
        >
      </div>
      <div class="transport">
        <button
          aria-label="Previous step"
          title="Previous step (←)"
          disabled={!ready || changing || !!error}
          onpointerdown={(e) => {
            e.preventDefault();
            e.currentTarget.setPointerCapture(e.pointerId);
            press('pointer', -1);
          }}
          onlostpointercapture={() => release('pointer')}
          onclick={(e) => {
            if (e.detail === 0) {
              press('accessible', -1);
              release('accessible');
            }
          }}>←</button
        >
        <button
          class="play"
          aria-label={playing ? 'Pause' : 'Play'}
          title="Play / pause (Space)"
          disabled={!ready || changing || !!error}
          onclick={toggle}>{playing ? 'Ⅱ' : '▶'}</button
        >
        <button
          aria-label="Next step"
          title="Next step (→)"
          disabled={!ready || changing || !!error}
          onpointerdown={(e) => {
            e.preventDefault();
            e.currentTarget.setPointerCapture(e.pointerId);
            press('pointer', 1);
          }}
          onlostpointercapture={() => release('pointer')}
          onclick={(e) => {
            if (e.detail === 0) {
              press('accessible', 1);
              release('accessible');
            }
          }}>→</button
        >
      </div>
      <button
        class="save"
        disabled={!ready || saving || changing || !!error}
        onclick={save}>{saving ? 'Saving…' : 'Save PNG'}</button
      >
    </footer>
    {#if notice}<p class="notice" role="alert">{notice}</p>{/if}
  </section>
</main>

<style>
  :global(*) {
    box-sizing: border-box;
  }
  :global(body) {
    margin: 0;
    background: #101110;
    color: #e6e9e2;
    font:
      14px system-ui,
      sans-serif;
  }
  :global(button),
  :global(select) {
    font: inherit;
  }
  main {
    margin: 28px auto;
    padding: 0 24px;
    max-width: none;
  }
  .settings {
    margin-bottom: 18px;
    display: flex;
    gap: 16px;
  }
  label {
    flex: 1;
    display: grid;
    gap: 8px;
    font-size: 11px;
    color: #9aa096;
  }
  .engine-label {
    flex: 0 0 155px;
  }
  select,
  button {
    background: #20231e;
    color: #e6e9e2;
    border: 1px solid #363b32;
    border-radius: 6px;
    padding: 10px;
    cursor: pointer;
  }
  select {
    width: 100%;
    min-width: 0;
    font-size: 12px;
  }
  button:hover:not(:disabled) {
    background: #30362b;
    border-color: #78876a;
  }
  button:focus-visible,
  select:focus-visible {
    outline: 2px solid #b6d78d;
    outline-offset: 3px;
  }
  button:disabled,
  select:disabled {
    opacity: 0.45;
    cursor: default;
  }
  footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin: 18px 0;
    font-size: 12px;
    color: #a2ad9c;
  }
  .field {
    position: relative;
    box-shadow: 0 0 0 1px #34392f;
    background: #00031e;
  }
  canvas {
    display: block;
    image-rendering: pixelated;
    width: 100%;
    height: 100%;
  }
  footer {
    gap: 12px;
  }
  .transport {
    display: flex;
    gap: 6px;
  }
  .transport button {
    width: 52px;
    height: 42px;
    font-size: 18px;
    touch-action: none;
    user-select: none;
  }
  .transport .play {
    background: #b6d78d;
    color: #182410;
    border-color: #b6d78d;
    font-size: 15px;
  }
  .transport .play:hover:not(:disabled) {
    background: #c8e7a6;
  }
  .frame {
    min-width: 100px;
    display: grid;
    gap: 4px;
  }
  .frame-number {
    color: #dee5d7;
    font-variant-numeric: tabular-nums;
  }
  .frame small {
    font-size: 10px;
    color: #78876e;
  }
  .save {
    font-size: 12px;
    min-width: 86px;
  }
  .notice {
    font-size: 10px;
    line-height: 1.5;
    color: #78876e;
  }
  .error {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    background: #161813;
    padding: 30px;
    text-align: center;
    color: #dfb996;
    overflow: auto;
  }
  .error p {
    max-width: 520px;
    overflow-wrap: anywhere;
  }
  .error button {
    margin-top: 16px;
  }
  @media (max-width: 600px) {
    main {
      margin: 16px 0;
    }
  }
</style>
