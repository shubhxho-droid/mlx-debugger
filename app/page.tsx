import About from "./about";
import Gallery from "./gallery";

export default function Page() {
  return (
    <div className="page">
      <header>
        <div className="brand">
          <svg width="36" height="36" viewBox="0 0 36 36" aria-hidden="true">
            <path
              fill="currentColor"
              d="M0 11 18 2l18 9-18 9zM0 18l5-2.5L18 22l13-6.5 5 2.5-18 9zM0 25l5-2.5L18 29l13-6.5 5 2.5-18 9z"
            />
          </svg>
          A visual tribute
        </div>
        <nav>
          <About />
          <a href="https://ml-explore.github.io/mlx/build/html/index.html">
            Docs
          </a>
          <a href="https://github.com/ml-explore/mlx">GitHub</a>
        </nav>
      </header>
      <Gallery>
        <h1>
          ML<span>X</span>
        </h1>
        <p>
          A tribute to Apple’s array framework for machine learning on Apple
          silicon.
        </p>
      </Gallery>
    </div>
  );
}
