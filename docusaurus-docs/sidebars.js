/** @type {import('@docusaurus/plugin-content-docs').SidebarsConfig} */
const sidebars = {
  tutorialSidebar: [
    'intro',
    {
      type: 'category',
      label: 'Getting Started',
      link: {type: 'generated-index', description: 'Install DeepSpeed, run your first job, and understand ZeRO.'},
      items: [
        'getting-started/installation',
        'getting-started/quick-start',
        'getting-started/deepspeed-zero-stages',
      ],
    },
    {
      type: 'category',
      label: 'Tutorials',
      link: {type: 'generated-index', description: 'Worked examples from a two-parameter linear model up to 560B-parameter multimodal training.'},
      items: [
        {
          type: 'category',
          label: '01 · Basics',
          items: [
            'tutorials/basic/neural-network',
            'tutorials/basic/convnet',
            'tutorials/basic/cifar10',
            'tutorials/basic/rnn',
          ],
        },
        {
          type: 'category',
          label: '02 · Intermediate',
          items: [
            'tutorials/intermediate/bayesian-nn',
            'tutorials/intermediate/stock-prediction',
            'tutorials/intermediate/mean-reversion-forecasting',
            // Ranking: 03 varies the OBJECTIVE, 04 varies the ARCHITECTURE.
            'tutorials/intermediate/learning-to-rank',
            'tutorials/intermediate/groupwise-ranking',
            'tutorials/intermediate/rl-trading',
            'tutorials/intermediate/riemann-scaling',
          ],
        },
        {
          type: 'category',
          label: '03 · LLMs',
          items: [
            'tutorials/llms/overview',
            'tutorials/llms/llm-finetuning',
            'tutorials/llms/glm53-moe-finetuning',
            'tutorials/llms/qwen38-hybrid-attention',
            'tutorials/llms/deepseek-mla',
            'tutorials/llms/moe-routing',
            'tutorials/llms/kimi-k3-reading-a-frontier-model',
            'tutorials/llms/trl-function-calling',
            'tutorials/llms/ocr-vision-language',
            // The alignment thread, in the order the literature arrived:
            // RLHF (2017-22) -> DPO family (2023-24) -> GRPO (Feb 2024)
            // -> online methods (2024) -> post-GRPO fixes (2025).
            'tutorials/llms/rlhf-reward-modeling',
            'tutorials/llms/preference-optimization',
            'tutorials/llms/grpo-training',
            'tutorials/llms/grpo-worked-example',
            'tutorials/llms/online-preference-methods',
            'tutorials/llms/beyond-grpo',
            'tutorials/llms/gpt-oss-finetuning',
            'tutorials/llms/qlora-memory',
            'tutorials/llms/zero3-nf4-partitioning',
            'tutorials/llms/multi-agent',
            'tutorials/llms/prefill-decode-scheduling',
            'tutorials/llms/agent-harness',
          ],
        },
        {
          type: 'category',
            label: '04 · Video-Text',
            items: [
              // Ordered to match 04_video_text/01..05 in the repository.
              'tutorials/multimodal/video-text-training',   // 01_hf_baseline
              'tutorials/multimodal/qwen-video-baseline',   // 02_qwen25vl
              'tutorials/multimodal/token-compression',     // 03_token_compression
              'tutorials/multimodal/streaming-video',
            'tutorials/multimodal/qwen3vl-finetuning',       // 04_streaming_memory
              'tutorials/multimodal/video-evaluation',      // 05_video_eval
            ],
          },
          {
            type: 'category',
            label: '05 · Video-Speech',
            items: [
              // Ordered to match 05_video_speech/01..04 in the repository.
              'tutorials/multimodal/video-speech-training', // 01_longcat_omni
              'tutorials/multimodal/omni-thinker-talker',   // 02_thinker_talker
              'tutorials/multimodal/duplex-streaming',      // 03_duplex_streaming
              'tutorials/multimodal/omni-evaluation',       // 04_omni_eval
            ],
        },
          {
            type: 'category',
            label: '06 · Protein Folding',
            items: [
              // Orientation first -- the I/O contract, which the four
              // architecture pages all assume. Then reading order: sequence,
              // pairs (AF2), pairs (AF3), coordinates.
              'tutorials/protein/shapes',
              'tutorials/protein/esm2',
              'tutorials/protein/evoformer',
              'tutorials/protein/pairformer',
              'tutorials/protein/structure-module',
            ],
          },
          {
            type: 'category',
            label: '07 · Physical AI',
            items: [
              // Lab 1 is deliberately the simplest thing that is still
              // real: MuJoCo contact physics and PPO written out. The
              // category escalates toward vision-language-action models,
              // where the sharding this course is about becomes necessary.
              'tutorials/physical/overview',
              'tutorials/physical/obstacle-hopper',
              'tutorials/physical/biped-stairs',
              'tutorials/physical/terrain-vision',
              'tutorials/physical/terrain-navigation',
              'tutorials/physical/mars-terrain',
              'tutorials/physical/mars-gpu-physics',
              'tutorials/physical/terrain-vlm',
              'tutorials/physical/long-traverse',
              'tutorials/physical/body-search',
              'tutorials/physical/perception-pays',
            ],
          },
          {
            type: 'category',
            label: '08 · Aerial Physics',
            items: [
              // Topic 7 ended with the machine as the constraint. This
              // topic changes the machine: a vehicle that leaves the
              // ground, where the budget is propellant rather than time.
              'tutorials/aerial/aerial-stabilization',
              'tutorials/aerial/barrel-roll',
              'tutorials/aerial/land-on-target',
              'tutorials/aerial/fly-on-mars',
              'tutorials/aerial/thruster-failure',
              'tutorials/aerial/learned-dynamics',
              'tutorials/aerial/teacher-student',
            ],
          },
      ],
    },
    {
      type: 'category',
      label: 'Guides',
      link: {type: 'generated-index', description: 'Deploying to SLURM clusters and single-user pods, and choosing hardware.'},
      items: [
        'guides/slurm-deployment',
        'guides/coreweave-setup',
        'guides/runpod-setup',
        'guides/hardware-requirements',
      ],
    },
    {
      type: 'category',
      label: 'Reference',
      link: {type: 'generated-index', description: 'DeepSpeed configuration keys and troubleshooting.'},
      items: [
        'reference/deepspeed-config',
        'reference/troubleshooting',
      ],
    },
    'contributing',
  ],
};

export default sidebars;
