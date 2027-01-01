// Turns each list of pictures marked "compare" into one picture with buttons,
// so that the differences show as you switch.
document.querySelectorAll(".compare").forEach(function (box) {
  var shots = Array.prototype.slice.call(box.querySelectorAll(".shot"));
  var choices = document.createElement("div");
  choices.className = "choices";
  choices.setAttribute("role", "group");
  choices.setAttribute("aria-label", box.getAttribute("data-label"));
  var buttons = shots.map(function (shot, index) {
    var button = document.createElement("button");
    button.type = "button";
    button.textContent = shot.getAttribute("data-name");
    button.addEventListener("click", function () { show(index); });
    choices.appendChild(button);
    return button;
  });
  function show(index) {
    shots.forEach(function (shot, n) {
      shot.classList.toggle("on", n === index);
      buttons[n].setAttribute("aria-pressed", String(n === index));
    });
  }
  box.insertBefore(choices, box.firstChild);
  box.classList.add("ready");
  show(0);
});
