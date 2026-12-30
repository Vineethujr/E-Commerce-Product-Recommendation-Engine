/* RecEngine Lab — Simple, clean interactive dashboard */
(() => {
  "use strict";

  const SURFACE_META = {
    home_feed: {
      title: "Home Feed",
      desc: "Personalized picks based on browsing, purchases, and trends.",
    },
    pdp_similar: {
      title: "Similar Items",
      desc: "Products closely matching the selected item and shopper behavior.",
    },
    cart_cross_sell: {
      title: "Cart Cross-Sell",
      desc: "Complementary items frequently paired with products in the cart.",
    },
    email_reengagement: {
      title: "Email Picks",
      desc: "High-intent recommendations tailored to bring this customer back.",
    },
  };

  const CHANNEL_COLORS = {
    u2i: "#3b5bdb",
    i2i: "#0ca678",
    content: "#6d28d9",
    copurchase: "#d97706",
    trending: "#868e96",
    cold_explore: "#e03131",
  };

  const CATEGORY_ACCENT = {
    Audio: "#3b5bdb",
    Computing: "#1971c2",
    Wearables: "#0ca678",
    "Home & Kitchen": "#d97706",
    Fitness: "#2b8a3e",
    Apparel: "#5c7cfa",
    Skincare: "#d6336c",
    Cameras: "#6d28d9",
    Gaming: "#e03131",
    Travel: "#0b7285",
  };

  const state = {
    surface: "home_feed",
    users: [],
    products: [],
    categories: [],
    selectedUserId: null,
    anchorProduct: null,
    cartProducts: [],
  };

  const $ = (id) => document.getElementById(id);

  const inrFormatter = new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  });

  function formatINR(amount) {
    return inrFormatter.format(Math.round(Number(amount) || 0));
  }

  function el(tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k === "style") node.setAttribute("style", v);
      else if (k.startsWith("on") && typeof v === "function") {
        node.addEventListener(k.slice(2).toLowerCase(), v);
      } else if (v !== null && v !== undefined && v !== false) {
        node.setAttribute(k, v === true ? "" : String(v));
      }
    }
    for (const child of Array.isArray(children) ? children : [children]) {
      if (child === null || child === undefined) continue;
      node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
    }
    return node;
  }

  function svgEl(tag, attrs = {}, children = []) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, String(v));
    }
    for (const c of children) node.appendChild(c);
    return node;
  }

  function categoryIcon(category) {
    const color = CATEGORY_ACCENT[category] || "#3b5bdb";
    const paths = {
      Audio: "M4 13v-2a8 8 0 0 1 16 0v2M4 13a2 2 0 0 1 2-2h1v6H6a2 2 0 0 1-2-2v-2zm16 0a2 2 0 0 0-2-2h-1v6h1a2 2 0 0 0 2-2v-2z",
      Computing: "M3 5h18v11H3zM8 20h8M12 16v4",
      Wearables: "M9 2h6l1 4H8zM9 22h6l1-4H8zM7 6h10v12H7z",
      "Home & Kitchen": "M5 9h11v6a4 4 0 0 1-4 4H9a4 4 0 0 1-4-4V9zm11 1h2a2 2 0 0 1 0 4h-2M8 5v2M12 4v3",
      Fitness: "M3 10v4M6 8v8M18 8v8M21 10v4M6 12h12",
      Apparel: "M8 4 4 7l2 3 2-1v11h8V9l2 1 2-3-4-3-2 2h-4z",
      Skincare: "M9 3h6v3H9zM7 9a5 5 0 0 1 10 0v9a3 3 0 0 1-3 3h-4a3 3 0 0 1-3-3V9z",
      Cameras: "M4 7h3l2-2h6l2 2h3v12H4zM12 10a3 3 0 1 0 0 6 3 3 0 0 0 0-6z",
      Gaming: "M6 12h4M8 10v4M15 11h.01M17.5 13.5h.01M4 8h16l1 9-3 2-3-3H9l-3 3-3-2z",
      Travel: "M9 6V4h6v2M5 6h14v14H5zM9 11v5M15 11v5",
    };
    const svg = svgEl(
      "svg",
      { viewBox: "0 0 24 24", fill: "none", stroke: color, "stroke-width": "1.9", "stroke-linecap": "round", "stroke-linejoin": "round" },
      [svgEl("path", { d: paths[category] || "M4 7h16v10H4z" })]
    );
    return el("div", { class: "art-icon", style: `border: 1.5px solid ${color}33` }, [svg]);
  }

  function toast(message) {
    const t = el("div", { class: "toast", text: message });
    $("toastRegion").appendChild(t);
    setTimeout(() => t.remove(), 2600);
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(txt || `HTTP ${res.status}`);
    }
    return res.json();
  }

  function initTheme() {
    const saved = localStorage.getItem("rec_theme") || "light";
    document.documentElement.setAttribute("data-theme", saved);
    $("btnTheme").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("rec_theme", next);
    });
  }

  function initDialogs() {
    document.querySelectorAll("[data-close]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const dlg = $(btn.getAttribute("data-close"));
        if (dlg && dlg.open) dlg.close();
      });
    });
    document.querySelectorAll("dialog.modal").forEach((dlg) => {
      dlg.addEventListener("click", (e) => {
        if (e.target === dlg) dlg.close();
      });
    });
  }

  function initTabs() {
    const tabs = Array.from(document.querySelectorAll("#surfaceTabs [role='tab']"));
    function activate(tab) {
      tabs.forEach((t) => t.setAttribute("aria-selected", t === tab ? "true" : "false"));
      state.surface = tab.dataset.surface;
      const isMetrics = state.surface === "metrics";
      $("recommendWorkspace").hidden = isMetrics;
      $("metricsPage").hidden = !isMetrics;
      if (isMetrics) {
        loadMetrics();
        loadHealth();
      } else {
        updateContextPanel();
        runRecommendations();
      }
    }
    tabs.forEach((tab, idx) => {
      tab.addEventListener("click", () => activate(tab));
      tab.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight") tabs[(idx + 1) % tabs.length].focus();
        if (e.key === "ArrowLeft") tabs[(idx - 1 + tabs.length) % tabs.length].focus();
      });
    });
  }

  async function loadHealth() {
    try {
      const h = await api("/api/health");
      $("statProducts").textContent = h.store.num_products;
      $("statUsers").textContent = h.store.num_users;
      $("statEvents").textContent = h.store.num_events.toLocaleString();
      $("statP50").textContent = `${h.serving.p50_latency_ms} ms`;
      $("statCache").textContent = `${Math.round(h.cache.hit_rate * 100)}%`;
      renderBanditTable(h.top_bandit_arms || []);
    } catch (err) {
      console.error("health failed", err);
    }
  }

  async function loadBootstrap() {
    const [usersData, prodsData] = await Promise.all([
      api("/api/users?limit=60"),
      api("/api/products?limit=200"),
    ]);
    state.users = usersData.items;
    state.products = prodsData.items;
    state.categories = prodsData.categories;

    const us = $("userSelect");
    us.replaceChildren();
    for (const u of state.users) {
      const tag = u.is_cold_user ? "[New] " : "";
      us.appendChild(
        el("option", { value: u.user_id, text: `${tag}${u.name} — ${u.persona}` })
      );
    }
    if (state.users.length) {
      state.selectedUserId = state.users[0].user_id;
      us.value = state.selectedUserId;
    }

    const cf = $("categoryFilter");
    const ciCat = $("ciCategory");
    cf.replaceChildren(el("option", { value: "all", text: "All" }));
    ciCat.replaceChildren();
    for (const c of state.categories) {
      cf.appendChild(el("option", { value: c, text: c }));
      ciCat.appendChild(el("option", { value: c, text: c }));
    }

    if (state.products.length) {
      state.anchorProduct = state.products[0];
      state.cartProducts = [state.products[0]];
    }

    renderUserSummary();
    updateContextPanel();
    await Promise.all([loadHealth(), runRecommendations()]);
  }

  function currentUserObj() {
    return state.users.find((u) => u.user_id === state.selectedUserId) || null;
  }

  function renderUserSummary() {
    const u = currentUserObj();
    const box = $("userSummary");
    box.replaceChildren();
    if (!u) return;
    box.appendChild(
      el("div", { class: "pill-row" }, [
        el("span", {
          class: `badge ${u.is_cold_user ? "badge-amber" : "badge-emerald"}`,
          text: u.is_cold_user ? `Cold-Start · ${u.event_count} events` : `${u.event_count} events`,
        }),
        el("span", { class: "badge", text: `Avg ${formatINR(u.avg_spend)}` }),
      ])
    );
    if (u.top_categories && u.top_categories.length) {
      box.appendChild(el("span", { text: `Likes: ${u.top_categories.join(", ")}` }));
    }
  }

  function updateContextPanel() {
    const panel = $("contextPanel");
    const clearBtn = $("btnClearCart");
    const title = $("contextTitle");
    if (state.surface === "pdp_similar") {
      panel.hidden = false;
      clearBtn.hidden = true;
      title.textContent = "Anchor Product";
    } else if (state.surface === "cart_cross_sell") {
      panel.hidden = false;
      clearBtn.hidden = false;
      title.textContent = "Shopping Cart";
    } else {
      panel.hidden = true;
    }
    renderContextSelection();
  }

  function renderContextSelection() {
    const box = $("contextSelection");
    box.replaceChildren();
    if (state.surface === "pdp_similar" && state.anchorProduct) {
      const p = state.anchorProduct;
      box.appendChild(el("div", { class: "sel-chip" }, [el("span", { text: `${p.title} (${formatINR(p.price)})` })]));
    } else if (state.surface === "cart_cross_sell") {
      if (!state.cartProducts.length) {
        box.appendChild(el("span", { class: "muted", text: "Cart is empty. Search above to add items." }));
      }
      for (const p of state.cartProducts) {
        box.appendChild(
          el("div", { class: "sel-chip" }, [
            el("span", { text: `${p.title} (${formatINR(p.price)})` }),
            el("button", {
              type: "button",
              "aria-label": `Remove ${p.title}`,
              text: "×",
              onClick: () => {
                state.cartProducts = state.cartProducts.filter((x) => x.product_id !== p.product_id);
                renderContextSelection();
                runRecommendations();
              },
            }),
          ])
        );
      }
    }
  }

  let searchTimer = null;
  function initContextSearch() {
    const input = $("contextSearch");
    const results = $("contextResults");
    input.addEventListener("input", () => {
      clearTimeout(searchTimer);
      const q = input.value.trim();
      searchTimer = setTimeout(async () => {
        try {
          const data = await api(`/api/products?q=${encodeURIComponent(q)}&limit=8`);
          results.replaceChildren();
          if (!data.items.length) {
            results.appendChild(el("li", {}, [el("span", { class: "muted", text: "No matches" })]));
          } else {
            for (const p of data.items) {
              results.appendChild(
                el("li", {}, [
                  el("button", {
                    type: "button",
                    onClick: () => {
                      if (state.surface === "pdp_similar") {
                        state.anchorProduct = p;
                      } else if (state.surface === "cart_cross_sell") {
                        if (!state.cartProducts.some((x) => x.product_id === p.product_id)) {
                          state.cartProducts.push(p);
                        }
                      }
                      input.value = "";
                      results.hidden = true;
                      renderContextSelection();
                      runRecommendations();
                    },
                  }, [
                    el("span", { text: p.title }),
                    el("span", { class: "muted", text: formatINR(p.price) }),
                  ]),
                ])
              );
            }
          }
          results.hidden = false;
        } catch (err) {
          console.error(err);
        }
      }, 120);
    });
    document.addEventListener("click", (e) => {
      if (!results.contains(e.target) && e.target !== input) results.hidden = true;
    });
    $("btnClearCart").addEventListener("click", () => {
      state.cartProducts = [];
      renderContextSelection();
      runRecommendations();
    });
  }

  function buildPayload() {
    const cat = $("categoryFilter").value;
    return {
      surface: state.surface === "metrics" ? "home_feed" : state.surface,
      user_id: state.selectedUserId,
      anchor_product_id: state.surface === "pdp_similar" && state.anchorProduct ? state.anchorProduct.product_id : null,
      cart_product_ids: state.surface === "cart_cross_sell" ? state.cartProducts.map((p) => p.product_id) : [],
      top_k: Number($("topK").value) || 12,
      use_ml_ranker: $("chkMlRanker").checked,
      exploration_strategy: $("exploreStrategy").value,
      exploration_rate: Number($("exploreRate").value),
      cold_start_boost: Number($("coldBoost").value),
      mmr_lambda: Number($("mmrLambda").value),
      max_per_brand: Number($("maxPerBrand").value) || 2,
      max_per_category: Number($("maxPerCategory").value) || 4,
      category_filter: cat === "all" ? null : cat,
      exclude_seen: $("chkExcludeSeen").checked,
      in_stock_only: $("chkInStock").checked,
    };
  }

  async function runRecommendations() {
    if (state.surface === "metrics") return;
    const meta = SURFACE_META[state.surface];
    $("surfaceHeading").textContent = meta.title;
    $("surfaceDesc").textContent = meta.desc;

    try {
      const resp = await api("/api/recommend", {
        method: "POST",
        body: JSON.stringify(buildPayload()),
      });
      renderTelemetry(resp.telemetry);
      renderGrid(resp.items);
    } catch (err) {
      toast(`Error: ${err.message}`);
    }
  }

  function renderTelemetry(t) {
    $("telLatency").textContent = `${t.latency_ms.toFixed(1)} ms`;
    $("telCandidates").textContent = t.total_candidates;
    $("telIld").textContent = t.intra_list_diversity.toFixed(2);
    $("telDiscovery").textContent = `${t.exploration_slots} explore · ${t.cold_items_surfaced} new`;
    $("telCacheState").textContent = t.cache_hit ? "Cached" : "Fresh";
    $("telCacheState").className = `badge ${t.cache_hit ? "badge-emerald" : ""}`;
    $("telExtra").textContent = `Ranker: ${t.ranker_backend} · ${t.unique_categories} categories · ${t.unique_brands} brands`;

    const umb = $("userModeBadge");
    umb.textContent = t.is_cold_user ? "Cold-Start" : "Personalized";
    umb.className = `badge ${t.is_cold_user ? "badge-amber" : "badge-emerald"}`;

    const tb = $("timingBar");
    tb.replaceChildren();
    const stages = [
      ["candidate_gen", "Candidate Gen", "#3b5bdb"],
      ["ml_ranking", "ML Ranker", "#0ca678"],
      ["exploration", "Exploration", "#d97706"],
      ["mmr_rerank", "MMR Diversity", "#6d28d9"],
    ];
    const sum = stages.reduce((a, [k]) => a + (t.stage_timings_ms[k] || 0), 0) || 1;
    for (const [key, label, color] of stages) {
      const ms = t.stage_timings_ms[key] || 0;
      const pct = Math.max(4, (ms / sum) * 100);
      tb.appendChild(
        el("div", {
          class: "timing-seg",
          style: `width:${pct}%; background:${color}`,
          title: `${label}: ${ms.toFixed(2)} ms`,
        })
      );
    }

    const cc = $("channelCounts");
    cc.replaceChildren();
    for (const [ch, cnt] of Object.entries(t.candidate_counts)) {
      if (cnt <= 0) continue;
      cc.appendChild(
        el("span", {
          class: "badge",
          style: `color:${CHANNEL_COLORS[ch] || "inherit"}`,
          text: `${ch}: ${cnt}`,
        })
      );
    }
  }

  function renderGrid(items) {
    const grid = $("recGrid");
    grid.replaceChildren();
    if (!items.length) {
      grid.appendChild(
        el("div", { class: "card-panel" }, [
          el("p", { class: "muted", text: "No products matched. Try loosening your filters." }),
        ])
      );
      return;
    }
    for (const item of items) {
      const p = item.product;
      const badges = [];
      if (item.is_cold_item) badges.push(el("span", { class: "badge badge-amber", text: "New" }));
      if (item.is_exploration) badges.push(el("span", { class: "badge badge-violet", text: "Explore" }));

      const priceNodes = [el("span", { class: "price", text: formatINR(p.price) })];
      if (p.discount_pct > 0) {
        priceNodes.push(el("span", { class: "price-old", text: formatINR(p.original_price) }));
      }

      grid.appendChild(
        el("article", { class: "card" }, [
          el("div", { class: "card-art" }, [
            el("span", { class: "card-rank", text: `#${item.rank}` }),
            categoryIcon(p.category),
            el("span", { class: "card-score", text: item.score.toFixed(2) }),
          ]),
          el("div", { class: "card-body" }, [
            badges.length ? el("div", { class: "pill-row" }, badges) : null,
            el("h3", { class: "card-title", text: p.title }),
            el("div", { class: "card-sub", text: `${p.brand} · ${p.category}` }),
            el("div", { class: "card-price-row" }, [
              el("div", {}, priceNodes),
              el("span", { class: "rating", text: `★ ${p.rating.toFixed(1)}` }),
            ]),
            el("p", { class: "card-reason", text: item.primary_reason }),
            el("div", { class: "card-actions" }, [
              el("div", { class: "action-group" }, [
                el("button", { type: "button", class: "btn-xs", text: "Click", onClick: () => logEvent(p, "click") }),
                el("button", { type: "button", class: "btn-xs", text: "Cart", onClick: () => logEvent(p, "add_to_cart") }),
                el("button", { type: "button", class: "btn-xs buy", text: "Buy", onClick: () => logEvent(p, "purchase") }),
              ]),
              el("button", { type: "button", class: "link-btn", text: "Why?", onClick: () => openExplain(item) }),
            ]),
          ]),
        ])
      );
    }
  }

  async function logEvent(product, eventType) {
    try {
      const res = await api("/api/events", {
        method: "POST",
        body: JSON.stringify({
          user_id: state.selectedUserId,
          product_id: product.product_id,
          event_type: eventType,
          surface: state.surface === "metrics" ? "home_feed" : state.surface,
        }),
      });
      if (eventType === "add_to_cart" && !state.cartProducts.some((x) => x.product_id === product.product_id)) {
        state.cartProducts.push(product);
      }
      const u = currentUserObj();
      if (u) {
        u.event_count = res.user_event_count;
        u.is_cold_user = res.is_cold_user;
        renderUserSummary();
      }
      const labels = { click: "Clicked", add_to_cart: "Added to cart", purchase: "Purchased" };
      toast(`${labels[eventType] || eventType}: ${product.title}`);
      await runRecommendations();
    } catch (err) {
      toast(`Event failed: ${err.message}`);
    }
  }

  function openExplain(item) {
    $("explainTitle").textContent = `#${item.rank} · ${item.product.title}`;
    const body = $("explainBody");
    body.replaceChildren();

    body.appendChild(el("p", { class: "muted", text: item.primary_reason, style: "margin-top:0" }));
    const sc = item.scores;
    const rows = [
      ["U2I Collaborative (SVD)", sc.u2i, "#3b5bdb"],
      ["I2I Collaborative (Cosine)", sc.i2i, "#0ca678"],
      ["Content Similarity", sc.content, "#6d28d9"],
      ["Co-Purchase Graph", sc.copurchase, "#d97706"],
      ["Trending Velocity", sc.trending, "#495057"],
      ["ML Ranker Score", sc.ml_score, "#099268"],
      ["Exploration Bonus", sc.exploration_bonus, "#ae3ec9"],
      ["New Item Boost", sc.cold_start_bonus, "#d9480f"],
      ["Final Score", sc.final_score, "#3b5bdb"],
    ];
    for (const [label, val, color] of rows) {
      const pct = Math.max(0, Math.min(100, val * 100));
      body.appendChild(
        el("div", { class: "bar-row" }, [
          el("span", { text: label }),
          el("div", { class: "bar-track" }, [
            el("div", { class: "bar-fill", style: `width:${pct}%; background:${color}` }),
          ]),
          el("strong", { text: val.toFixed(3), style: "text-align:right;font-variant-numeric:tabular-nums" }),
        ])
      );
    }

    const details = el("details", { class: "more-settings", style: "margin-top:14px" }, [
      el("summary", { text: "ML Feature Vector (16 features)" }),
    ]);
    const tbl = el("table", { class: "data-table", style: "margin-top:8px" });
    const tb = el("tbody");
    for (const [k, v] of Object.entries(item.features || {})) {
      tb.appendChild(el("tr", {}, [el("td", { text: k }), el("td", { class: "num", text: Number(v).toFixed(4) })]));
    }
    tbl.appendChild(tb);
    details.appendChild(el("div", { class: "table-wrap" }, [tbl]));
    body.appendChild(details);

    $("explainDialog").showModal();
  }

  async function openHistory() {
    if (!state.selectedUserId) return;
    try {
      const data = await api(`/api/users/${encodeURIComponent(state.selectedUserId)}/history?limit=20`);
      $("historyTitle").textContent = `${data.user.name} (${data.total_events} events)`;
      const body = $("historyBody");
      body.replaceChildren();
      if (!data.events.length) {
        body.appendChild(el("p", { class: "muted", text: "No activity yet — this is a brand-new customer." }));
      } else {
        const tbl = el("table", { class: "data-table" }, [
          el("thead", {}, [
            el("tr", {}, [
              el("th", { text: "Event" }),
              el("th", { text: "Product" }),
              el("th", { text: "Category" }),
            ]),
          ]),
        ]);
        const tb = el("tbody");
        for (const ev of data.events) {
          tb.appendChild(
            el("tr", {}, [
              el("td", {}, [el("span", { class: "badge badge-accent", text: ev.event_type })]),
              el("td", { text: ev.product_title }),
              el("td", { text: ev.category }),
            ])
          );
        }
        tbl.appendChild(tb);
        body.appendChild(el("div", { class: "table-wrap" }, [tbl]));
      }
      $("historyDialog").showModal();
    } catch (err) {
      toast(`Could not load history: ${err.message}`);
    }
  }

  async function loadMetrics() {
    try {
      const report = await api("/api/metrics");
      renderMetrics(report);
    } catch (err) {
      toast(`Metrics error: ${err.message}`);
    }
  }

  function renderMetrics(report) {
    const sp = report.split;
    $("evalSplitBadge").textContent = `Train ${sp.train_events} · Val ${sp.val_label_events} · Test ${sp.test_events}`;

    const tbody = document.querySelector("#evalTable tbody");
    tbody.replaceChildren();
    for (const row of report.comparison) {
      const hl = row.key === "ml" || row.key === "ml_mmr";
      tbody.appendChild(
        el("tr", { class: hl ? "highlight-row" : "" }, [
          el("td", { text: row.strategy }),
          el("td", { class: "num", text: row.ndcg_at_k.toFixed(4) }),
          el("td", { class: "num", text: row.recall_at_k.toFixed(4) }),
          el("td", { class: "num", text: row.precision_at_k.toFixed(4) }),
          el("td", { class: "num", text: row.mrr.toFixed(4) }),
          el("td", { class: "num", text: row.hit_rate_at_k.toFixed(4) }),
          el("td", { class: "num", text: `${(row.catalog_coverage * 100).toFixed(1)}%` }),
          el("td", { class: "num", text: row.intra_list_diversity.toFixed(3) }),
          el("td", { class: "num", text: `${row.avg_latency_ms.toFixed(2)} ms` }),
        ])
      );
    }

    const chart = $("evalChart");
    chart.replaceChildren();
    const w = 540, h = 230, padL = 44, padB = 52, padT = 18;
    const plotW = w - padL - 16;
    const plotH = h - padB - padT;
    const maxVal = Math.max(0.05, ...report.comparison.flatMap((r) => [r.ndcg_at_k, r.recall_at_k])) * 1.15;

    const svgChildren = [];
    for (let i = 0; i <= 4; i++) {
      const y = padT + (plotH * i) / 4;
      const val = maxVal * (1 - i / 4);
      svgChildren.push(svgEl("line", { x1: padL, y1: y, x2: w - 12, y2: y, stroke: "var(--border)", "stroke-dasharray": "3 3" }));
      const txt = svgEl("text", { x: padL - 6, y: y + 4, "text-anchor": "end", fill: "var(--text-muted)", "font-size": "10" });
      txt.textContent = val.toFixed(2);
      svgChildren.push(txt);
    }

    const groupW = plotW / report.comparison.length;
    report.comparison.forEach((row, idx) => {
      const gx = padL + idx * groupW;
      const bw = Math.min(20, groupW * 0.34);
      const h1 = (row.ndcg_at_k / maxVal) * plotH;
      const h2 = (row.recall_at_k / maxVal) * plotH;
      svgChildren.push(svgEl("rect", { x: gx + groupW * 0.5 - bw - 2, y: padT + plotH - h1, width: bw, height: h1, rx: 3, fill: "#3b5bdb" }));
      svgChildren.push(svgEl("rect", { x: gx + groupW * 0.5 + 2, y: padT + plotH - h2, width: bw, height: h2, rx: 3, fill: "#0ca678" }));
      const lbl = svgEl("text", { x: gx + groupW * 0.5, y: h - 28, "text-anchor": "middle", fill: "var(--text-muted)", "font-size": "9.5" });
      lbl.textContent = row.strategy.replace(" (TF-IDF)", "").replace(" (SVD + I2I)", "").replace("Heuristic", "Heur");
      svgChildren.push(lbl);
    });

    svgChildren.push(svgEl("rect", { x: padL, y: h - 13, width: 10, height: 10, rx: 2, fill: "#3b5bdb" }));
    const l1 = svgEl("text", { x: padL + 14, y: h - 4, fill: "var(--text-muted)", "font-size": "10.5" });
    l1.textContent = `NDCG@${report.k}`;
    svgChildren.push(l1);
    svgChildren.push(svgEl("rect", { x: padL + 84, y: h - 13, width: 10, height: 10, rx: 2, fill: "#0ca678" }));
    const l2 = svgEl("text", { x: padL + 98, y: h - 4, fill: "var(--text-muted)", "font-size": "10.5" });
    l2.textContent = `Recall@${report.k}`;
    svgChildren.push(l2);

    chart.appendChild(svgEl("svg", { viewBox: `0 0 ${w} ${h}`, style: "width:100%;height:auto" }, svgChildren));

    const tm = report.ranker.training_metrics || {};
    $("rankerAucInfo").textContent = `GBDT AUC ${tm.gbdt_roc_auc ?? "—"} · LogReg ${tm.logreg_roc_auc ?? "—"}`;
    const fc = $("featureChart");
    fc.replaceChildren();
    const entries = Object.entries(report.ranker.feature_importances || {}).slice(0, 8);
    const maxImp = Math.max(0.01, ...entries.map(([, v]) => v));
    for (const [name, val] of entries) {
      fc.appendChild(
        el("div", { class: "bar-row" }, [
          el("span", { text: name }),
          el("div", { class: "bar-track" }, [
            el("div", { class: "bar-fill", style: `width:${(val / maxImp) * 100}%` }),
          ]),
          el("strong", { text: `${(val * 100).toFixed(1)}%`, style: "text-align:right;font-variant-numeric:tabular-nums" }),
        ])
      );
    }
  }

  function renderBanditTable(arms) {
    const tb = document.querySelector("#banditTable tbody");
    tb.replaceChildren();
    for (const a of arms) {
      tb.appendChild(
        el("tr", {}, [
          el("td", { text: a.title }),
          el("td", { class: "num", text: a.pulls }),
          el("td", { class: "num", text: a.alpha.toFixed(1) }),
          el("td", { class: "num", text: a.beta.toFixed(1) }),
          el("td", { class: "num", text: a.est_reward.toFixed(4) }),
        ])
      );
    }
  }

  function bindControls() {
    $("userSelect").addEventListener("change", (e) => {
      state.selectedUserId = e.target.value;
      renderUserSummary();
      runRecommendations();
    });

    const sliderPairs = [
      ["exploreRate", "exploreRateOut"],
      ["coldBoost", "coldBoostOut"],
      ["mmrLambda", "mmrLambdaOut"],
    ];
    for (const [sid, oid] of sliderPairs) {
      const s = $(sid);
      const o = $(oid);
      s.addEventListener("input", () => {
        o.textContent = Number(s.value).toFixed(2);
      });
      s.addEventListener("change", runRecommendations);
    }

    ["chkMlRanker", "exploreStrategy", "maxPerBrand", "maxPerCategory", "topK", "categoryFilter", "chkExcludeSeen", "chkInStock"].forEach((id) => {
      $(id).addEventListener("change", runRecommendations);
    });

    $("btnRefresh").addEventListener("click", runRecommendations);
    $("btnViewHistory").addEventListener("click", openHistory);

    $("btnToggleDetails").addEventListener("click", () => {
      const box = $("pipelineDetails");
      const btn = $("btnToggleDetails");
      const opening = box.hidden;
      box.hidden = !opening;
      btn.setAttribute("aria-expanded", String(opening));
      btn.textContent = opening ? "Hide details" : "Details";
    });

    $("btnResetControls").addEventListener("click", () => {
      $("chkMlRanker").checked = true;
      $("exploreStrategy").value = "thompson";
      $("exploreRate").value = "0.15";
      $("exploreRateOut").textContent = "0.15";
      $("coldBoost").value = "0.25";
      $("coldBoostOut").textContent = "0.25";
      $("mmrLambda").value = "0.72";
      $("mmrLambdaOut").textContent = "0.72";
      $("maxPerBrand").value = "2";
      $("maxPerCategory").value = "4";
      $("topK").value = "12";
      $("categoryFilter").value = "all";
      $("chkExcludeSeen").checked = false;
      $("chkInStock").checked = true;
      runRecommendations();
    });

    $("btnRetrain").addEventListener("click", async () => {
      const btn = $("btnRetrain");
      btn.disabled = true;
      btn.textContent = "Retraining…";
      try {
        const rep = await api("/api/train", { method: "POST" });
        toast(`Model retrained (AUC ${rep.ranker.training_metrics.gbdt_roc_auc})`);
        if (state.surface === "metrics") renderMetrics(rep);
        else await runRecommendations();
      } catch (err) {
        toast(`Retrain failed: ${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = "Retrain ML Model";
      }
    });

    $("btnAddColdItem").addEventListener("click", () => {
      $("coldItemDialog").showModal();
    });

    $("coldItemForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const tags = $("ciTags").value.split(",").map((t) => t.trim()).filter(Boolean);
        const res = await api("/api/products", {
          method: "POST",
          body: JSON.stringify({
            title: $("ciTitle").value.trim(),
            category: $("ciCategory").value,
            brand: $("ciBrand").value.trim(),
            price: Number($("ciPrice").value),
            color: $("ciColor").value.trim() || "Obsidian",
            tags,
          }),
        });
        $("coldItemDialog").close();
        $("coldItemForm").reset();
        state.products.push(res.product);
        toast(`Added ${res.product.title}`);
        await runRecommendations();
      } catch (err) {
        toast(`Add item failed: ${err.message}`);
      }
    });
  }

  initTheme();
  initDialogs();
  initTabs();
  initContextSearch();
  bindControls();
  loadBootstrap();
})();
