// Animates the panogif illustration on the landing page.
(function () {
  var svg = document.getElementById("demo");
  if (!svg) return;
  var reveal = document.getElementById("reveal-path");
  var frameClip = document.getElementById("frame-clip-rect");
  var frame = document.getElementById("frame");
  var rider = document.getElementById("rider");
  var play = document.getElementById("play");
  var scrub = document.getElementById("scrub");
  var readout = document.getElementById("readout");

  var FRAMES = 150, SECONDS = 9, HOLD = 1.5;
  var W = 360, H = 390;

  // Camera position for a frame: a left-to-right pan with a little hand shake.
  function camera(n) {
    var t = n / (FRAMES - 1);
    var ease = t * t * (3 - 2 * t);
    return {
      x: 10 + ease * (980 - W),
      y: 35 + 17 * Math.sin(t * 11) + 7 * Math.sin(t * 29)
    };
  }

  function draw(n) {
    var d = "";
    for (var i = 0; i <= n; i += 1) {
      var c = camera(i);
      d += "M" + c.x.toFixed(1) + " " + c.y.toFixed(1) + "h" + W + "v" + H + "h-" + W + "z";
    }
    var now = camera(n);
    reveal.setAttribute("d", d);
    frameClip.setAttribute("x", now.x);
    frameClip.setAttribute("y", now.y);
    frame.setAttribute("transform", "translate(" + now.x + " " + now.y + ")");
    // The rider moves along the road, a little faster than the camera at first.
    var t = n / (FRAMES - 1);
    rider.setAttribute("transform", "translate(" + (150 + 690 * t) + " 372)");
    scrub.value = n;
    var label = "frame " + String(n + 1).padStart(3, "0") + " / " + FRAMES;
    readout.textContent = label;
    scrub.setAttribute("aria-valuetext", label);
  }

  var reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  var playing = false, position = 0, last = null, request = 0;

  function tick(time) {
    if (!playing) return;
    if (last !== null) position += (time - last) / 1000;
    last = time;
    if (position > SECONDS + HOLD) position = 0;
    draw(Math.min(FRAMES - 1, Math.floor(position / SECONDS * FRAMES)));
    request = requestAnimationFrame(tick);
  }

  function setPlaying(on) {
    playing = on;
    last = null;
    cancelAnimationFrame(request);
    play.textContent = on ? "Pause" : "Play";
    if (on) request = requestAnimationFrame(tick);
  }

  play.addEventListener("click", function () { setPlaying(!playing); });
  scrub.addEventListener("input", function () {
    setPlaying(false);
    var n = Number(scrub.value);
    position = n / FRAMES * SECONDS;
    draw(n);
  });
  reduced.addEventListener("change", function () { if (reduced.matches) setPlaying(false); });

  document.getElementById("transport").hidden = false;
  if (reduced.matches) {
    position = 0.62 * SECONDS;
    draw(Math.floor(0.62 * FRAMES));
  } else {
    draw(0);
    setPlaying(true);
  }
})();
