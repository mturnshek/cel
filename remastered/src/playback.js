export class Playback {
  playing = false;
  holds = new Map();
  next = null;
  now = 0;
  toggle(now) {
    this.now = now;
    this.holds.clear();
    this.playing = !this.playing;
    this.next = this.playing ? now + 1000 / 60 : null;
  }
  press(source, direction, now) {
    this.now = now;
    if (this.holds.has(source)) return 0;
    this.playing = false;
    this.holds.set(source, { direction, start: now });
    this.next = now + 100;
    return direction;
  }
  active() {
    return [...this.holds.values()].at(-1);
  }
  interval(at, hold = this.active()) {
    if (hold && at + 1e-7 >= hold.start + 5000) return 1000 / 2400;
    return hold && at + 1e-7 >= hold.start + 500 ? 1000 / 240 : 1000 / 60;
  }
  after(at, hold = this.active()) {
    const next = at + this.interval(at, hold);
    if (hold) {
      if (at + 1e-7 < hold.start + 500) return Math.min(next, hold.start + 500);
      if (at + 1e-7 < hold.start + 5000)
        return Math.min(next, hold.start + 5000);
    }
    return next;
  }
  release(source, now) {
    this.now = now;
    const active = [...this.holds.keys()].at(-1);
    if (!this.holds.delete(source) || active !== source) return;
    const hold = this.active();
    this.next = hold ? Math.max(hold.start + 100, this.after(now, hold)) : null;
  }
  clear() {
    this.holds.clear();
    if (!this.playing) this.next = null;
  }
  pause() {
    this.playing = false;
    this.holds.clear();
    this.next = null;
  }
  update(now) {
    this.now = now;
    if (this.next === null) return 0;
    // The 2,400 fps tier needs 40 steps per 60 Hz redraw. Allow two
    // redraws of catch-up while keeping long stalls bounded.
    const limit = this.interval(now) < 1000 / 240 ? 80 : 8;
    let steps = 0;
    while (this.next <= now + 1e-7 && steps < limit) {
      steps++;
      this.next = this.after(this.next);
    }
    if (this.next <= now + 1e-7) this.next = this.after(now);
    return steps ? steps * (this.active()?.direction ?? 1) : 0;
  }
}
