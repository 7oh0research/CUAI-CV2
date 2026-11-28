# VTC prune-bench report (quick)
model: `llava-hf/llava-1.5-7b-hf` | methods: random, pool2d, visionzip, divprune, fastv, pdrop, dart | budgets: [144, 64, 36]

## 1. Controls and blind filter (H3 premise)
blind = solved by vanilla under both `blank` and `noimage`. Benchmarks with blind_frac >= 0.1 enter the ranking test.

| bench       |   n |   chance |   acc_image |   acc_blank |   acc_noimage |    LPR |     p |   blind_frac |   parse_ok | in_rank_test   |
|:------------|----:|---------:|------------:|------------:|--------------:|-------:|------:|-------------:|-----------:|:---------------|
| ai2d        | 100 |    0.250 |       0.500 |       0.400 |         0.400 |  0.600 | 0.001 |        0.320 |      1.000 | True           |
| chartqa     | 100 |    0.000 |       0.150 |       0.120 |         0.160 |  1.067 | 0.000 |        0.110 |      1.000 | True           |
| gqa         | 100 |    0.000 |       0.620 |       0.310 |         0.320 |  0.516 | 0.000 |        0.250 |      1.000 | True           |
| mmbench     | 100 |    0.264 |       0.790 |       0.430 |         0.410 |  0.277 | 0.001 |        0.290 |      1.000 | True           |
| mme         | 100 |    0.500 |       0.820 |       0.450 |         0.480 | -0.063 | 0.691 |        0.180 |      1.000 | True           |
| mmstar      | 100 |    0.250 |       0.330 |       0.280 |         0.250 |  0.000 | 0.538 |        0.180 |      1.000 | True           |
| ocrbench    | 100 |    0.000 |       0.200 |       0.010 |         0.000 |  0.000 | 1.000 |        0.000 |      1.000 | False          |
| pope        | 100 |    0.500 |       0.860 |       0.490 |         0.460 | -0.111 | 0.816 |        0.180 |      1.000 | True           |
| realworldqa | 100 |    0.163 |       0.660 |       0.400 |         0.390 |  0.457 | 0.000 |        0.300 |      1.000 | True           |
| scienceqa   | 100 |    0.346 |       0.670 |       0.550 |         0.600 |  0.784 | 0.000 |        0.490 |      1.000 | True           |
| seedbench   | 100 |    0.250 |       0.680 |       0.390 |         0.410 |  0.372 | 0.000 |        0.290 |      1.000 | True           |
| textvqa     | 100 |    0.000 |       0.380 |       0.030 |         0.100 |  0.263 | 0.000 |        0.020 |      1.000 | False          |
| vizwiz      | 100 |    0.000 |       0.460 |       0.470 |         0.460 |  1.000 | 0.000 |        0.440 |      1.000 | True           |

## 2. Retention (acc / vanilla acc on the same subset)

| bench       |   budget | method    |   all |   nonblind |
|:------------|---------:|:----------|------:|-----------:|
| ai2d        |       36 | dart      | 0.980 |      0.950 |
| ai2d        |       36 | divprune  | 1.020 |      1.100 |
| ai2d        |       36 | fastv     | 0.960 |      0.850 |
| ai2d        |       36 | pdrop     | 0.920 |      0.750 |
| ai2d        |       36 | pool2d    | 0.800 |      0.500 |
| ai2d        |       36 | random    | 0.860 |      0.750 |
| ai2d        |       36 | visionzip | 1.100 |      1.350 |
| ai2d        |       64 | dart      | 0.860 |      0.750 |
| ai2d        |       64 | divprune  | 1.020 |      1.150 |
| ai2d        |       64 | fastv     | 1.060 |      1.100 |
| ai2d        |       64 | pdrop     | 1.060 |      1.100 |
| ai2d        |       64 | pool2d    | 0.800 |      0.500 |
| ai2d        |       64 | random    | 0.940 |      0.950 |
| ai2d        |       64 | visionzip | 1.060 |      1.250 |
| ai2d        |      144 | dart      | 0.920 |      0.900 |
| ai2d        |      144 | divprune  | 0.960 |      0.950 |
| ai2d        |      144 | fastv     | 1.020 |      1.100 |
| ai2d        |      144 | pdrop     | 0.980 |      1.000 |
| ai2d        |      144 | pool2d    | 0.920 |      0.850 |
| ai2d        |      144 | random    | 1.000 |      0.950 |
| ai2d        |      144 | visionzip | 1.000 |      1.050 |
| chartqa     |       36 | dart      | 1.000 |      1.000 |
| chartqa     |       36 | divprune  | 1.000 |      1.200 |
| chartqa     |       36 | fastv     | 0.867 |      0.600 |
| chartqa     |       36 | pdrop     | 0.733 |      0.400 |
| chartqa     |       36 | pool2d    | 1.000 |      1.000 |
| chartqa     |       36 | random    | 1.000 |      1.000 |
| chartqa     |       36 | visionzip | 1.000 |      0.800 |
| chartqa     |       64 | dart      | 1.000 |      1.000 |
| chartqa     |       64 | divprune  | 1.200 |      1.600 |
| chartqa     |       64 | fastv     | 0.867 |      0.600 |
| chartqa     |       64 | pdrop     | 0.800 |      0.600 |
| chartqa     |       64 | pool2d    | 1.000 |      1.000 |
| chartqa     |       64 | random    | 0.800 |      0.400 |
| chartqa     |       64 | visionzip | 1.067 |      1.000 |
| chartqa     |      144 | dart      | 0.867 |      0.600 |
| chartqa     |      144 | divprune  | 0.933 |      0.800 |
| chartqa     |      144 | fastv     | 0.933 |      0.800 |
| chartqa     |      144 | pdrop     | 0.867 |      0.600 |
| chartqa     |      144 | pool2d    | 0.800 |      0.400 |
| chartqa     |      144 | random    | 0.933 |      0.800 |
| chartqa     |      144 | visionzip | 1.000 |      1.000 |
| gqa         |       36 | dart      | 0.661 |      0.463 |
| gqa         |       36 | divprune  | 0.806 |      0.659 |
| gqa         |       36 | fastv     | 0.597 |      0.293 |
| gqa         |       36 | pdrop     | 0.629 |      0.341 |
| gqa         |       36 | pool2d    | 0.806 |      0.659 |
| gqa         |       36 | random    | 0.790 |      0.683 |
| gqa         |       36 | visionzip | 0.790 |      0.634 |
| gqa         |       64 | dart      | 0.774 |      0.659 |
| gqa         |       64 | divprune  | 0.855 |      0.707 |
| gqa         |       64 | fastv     | 0.710 |      0.463 |
| gqa         |       64 | pdrop     | 0.694 |      0.439 |
| gqa         |       64 | pool2d    | 0.823 |      0.707 |
| gqa         |       64 | random    | 0.887 |      0.829 |
| gqa         |       64 | visionzip | 0.790 |      0.732 |
| gqa         |      144 | dart      | 0.871 |      0.829 |
| gqa         |      144 | divprune  | 0.919 |      0.878 |
| gqa         |      144 | fastv     | 0.871 |      0.707 |
| gqa         |      144 | pdrop     | 0.839 |      0.732 |
| gqa         |      144 | pool2d    | 0.839 |      0.756 |
| gqa         |      144 | random    | 0.871 |      0.805 |
| gqa         |      144 | visionzip | 0.903 |      0.878 |
| mmbench     |       36 | dart      | 0.962 |      0.944 |
| mmbench     |       36 | divprune  | 1.038 |      1.037 |
| mmbench     |       36 | fastv     | 0.886 |      0.852 |
| mmbench     |       36 | pdrop     | 0.810 |      0.741 |
| mmbench     |       36 | pool2d    | 0.797 |      0.667 |
| mmbench     |       36 | random    | 0.975 |      0.907 |
| mmbench     |       36 | visionzip | 1.076 |      1.056 |
| mmbench     |       64 | dart      | 1.013 |      1.037 |
| mmbench     |       64 | divprune  | 1.051 |      1.037 |
| mmbench     |       64 | fastv     | 0.975 |      0.981 |
| mmbench     |       64 | pdrop     | 0.962 |      0.944 |
| mmbench     |       64 | pool2d    | 0.911 |      0.833 |
| mmbench     |       64 | random    | 0.987 |      0.944 |
| mmbench     |       64 | visionzip | 1.013 |      1.019 |
| mmbench     |      144 | dart      | 1.000 |      1.019 |
| mmbench     |      144 | divprune  | 1.038 |      1.037 |
| mmbench     |      144 | fastv     | 0.987 |      1.000 |
| mmbench     |      144 | pdrop     | 0.987 |      1.000 |
| mmbench     |      144 | pool2d    | 1.013 |      1.000 |
| mmbench     |      144 | random    | 1.063 |      1.056 |
| mmbench     |      144 | visionzip | 1.025 |      1.037 |
| mme         |       36 | dart      | 0.780 |      0.716 |
| mme         |       36 | divprune  | 0.841 |      0.821 |
| mme         |       36 | fastv     | 0.805 |      0.746 |
| mme         |       36 | pdrop     | 0.707 |      0.627 |
| mme         |       36 | pool2d    | 0.707 |      0.627 |
| mme         |       36 | random    | 0.866 |      0.851 |
| mme         |       36 | visionzip | 0.854 |      0.821 |
| mme         |       64 | dart      | 0.841 |      0.791 |
| mme         |       64 | divprune  | 0.866 |      0.866 |
| mme         |       64 | fastv     | 0.866 |      0.821 |
| mme         |       64 | pdrop     | 0.744 |      0.687 |
| mme         |       64 | pool2d    | 0.780 |      0.716 |
| mme         |       64 | random    | 0.902 |      0.896 |
| mme         |       64 | visionzip | 0.890 |      0.866 |
| mme         |      144 | dart      | 0.878 |      0.836 |
| mme         |      144 | divprune  | 0.915 |      0.910 |
| mme         |      144 | fastv     | 0.927 |      0.910 |
| mme         |      144 | pdrop     | 0.902 |      0.881 |
| mme         |      144 | pool2d    | 0.854 |      0.821 |
| mme         |      144 | random    | 0.878 |      0.851 |
| mme         |      144 | visionzip | 0.927 |      0.910 |
| mmstar      |       36 | dart      | 0.848 |      0.680 |
| mmstar      |       36 | divprune  | 0.939 |      0.760 |
| mmstar      |       36 | fastv     | 0.758 |      0.640 |
| mmstar      |       36 | pdrop     | 0.727 |      0.640 |
| mmstar      |       36 | pool2d    | 0.788 |      0.440 |
| mmstar      |       36 | random    | 0.970 |      0.720 |
| mmstar      |       36 | visionzip | 0.788 |      0.640 |
| mmstar      |       64 | dart      | 0.818 |      0.720 |
| mmstar      |       64 | divprune  | 0.879 |      0.720 |
| mmstar      |       64 | fastv     | 0.848 |      0.800 |
| mmstar      |       64 | pdrop     | 0.788 |      0.680 |
| mmstar      |       64 | pool2d    | 0.970 |      0.680 |
| mmstar      |       64 | random    | 0.848 |      0.720 |
| mmstar      |       64 | visionzip | 0.939 |      0.840 |
| mmstar      |      144 | dart      | 0.909 |      0.880 |
| mmstar      |      144 | divprune  | 1.000 |      0.920 |
| mmstar      |      144 | fastv     | 0.970 |      1.000 |
| mmstar      |      144 | pdrop     | 1.030 |      1.040 |
| mmstar      |      144 | pool2d    | 0.970 |      0.760 |
| mmstar      |      144 | random    | 1.030 |      1.000 |
| mmstar      |      144 | visionzip | 1.091 |      0.960 |
| ocrbench    |       36 | dart      | 0.800 |      0.800 |
| ocrbench    |       36 | divprune  | 0.650 |      0.650 |
| ocrbench    |       36 | fastv     | 0.350 |      0.350 |
| ocrbench    |       36 | pdrop     | 0.200 |      0.200 |
| ocrbench    |       36 | pool2d    | 0.250 |      0.250 |
| ocrbench    |       36 | random    | 0.300 |      0.300 |
| ocrbench    |       36 | visionzip | 0.800 |      0.800 |
| ocrbench    |       64 | dart      | 0.900 |      0.900 |
| ocrbench    |       64 | divprune  | 0.650 |      0.650 |
| ocrbench    |       64 | fastv     | 0.450 |      0.450 |
| ocrbench    |       64 | pdrop     | 0.200 |      0.200 |
| ocrbench    |       64 | pool2d    | 0.450 |      0.450 |
| ocrbench    |       64 | random    | 0.400 |      0.400 |
| ocrbench    |       64 | visionzip | 0.900 |      0.900 |
| ocrbench    |      144 | dart      | 0.900 |      0.900 |
| ocrbench    |      144 | divprune  | 0.800 |      0.800 |
| ocrbench    |      144 | fastv     | 1.000 |      1.000 |
| ocrbench    |      144 | pdrop     | 0.450 |      0.450 |
| ocrbench    |      144 | pool2d    | 0.700 |      0.700 |
| ocrbench    |      144 | random    | 0.650 |      0.650 |
| ocrbench    |      144 | visionzip | 1.000 |      1.000 |
| pope        |       36 | dart      | 0.849 |      0.797 |
| pope        |       36 | divprune  | 0.953 |      0.942 |
| pope        |       36 | fastv     | 0.709 |      0.623 |
| pope        |       36 | pdrop     | 0.686 |      0.594 |
| pope        |       36 | pool2d    | 0.953 |      0.928 |
| pope        |       36 | random    | 0.930 |      0.913 |
| pope        |       36 | visionzip | 0.895 |      0.870 |
| pope        |       64 | dart      | 0.849 |      0.797 |
| pope        |       64 | divprune  | 0.977 |      0.986 |
| pope        |       64 | fastv     | 0.756 |      0.681 |
| pope        |       64 | pdrop     | 0.756 |      0.681 |
| pope        |       64 | pool2d    | 0.930 |      0.899 |
| pope        |       64 | random    | 0.965 |      0.942 |
| pope        |       64 | visionzip | 0.953 |      0.928 |
| pope        |      144 | dart      | 0.907 |      0.870 |
| pope        |      144 | divprune  | 1.012 |      1.029 |
| pope        |      144 | fastv     | 0.919 |      0.884 |
| pope        |      144 | pdrop     | 0.907 |      0.870 |
| pope        |      144 | pool2d    | 1.035 |      1.029 |
| pope        |      144 | random    | 1.012 |      1.000 |
| pope        |      144 | visionzip | 0.977 |      0.957 |
| realworldqa |       36 | dart      | 0.833 |      0.750 |
| realworldqa |       36 | divprune  | 0.864 |      0.861 |
| realworldqa |       36 | fastv     | 0.773 |      0.611 |
| realworldqa |       36 | pdrop     | 0.803 |      0.667 |
| realworldqa |       36 | pool2d    | 0.742 |      0.639 |
| realworldqa |       36 | random    | 0.727 |      0.611 |
| realworldqa |       36 | visionzip | 0.894 |      0.861 |
| realworldqa |       64 | dart      | 0.833 |      0.778 |
| realworldqa |       64 | divprune  | 0.864 |      0.833 |
| realworldqa |       64 | fastv     | 0.833 |      0.722 |
| realworldqa |       64 | pdrop     | 0.803 |      0.667 |
| realworldqa |       64 | pool2d    | 0.727 |      0.583 |
| realworldqa |       64 | random    | 0.742 |      0.639 |
| realworldqa |       64 | visionzip | 0.894 |      0.889 |
| realworldqa |      144 | dart      | 0.909 |      0.917 |
| realworldqa |      144 | divprune  | 0.848 |      0.861 |
| realworldqa |      144 | fastv     | 0.909 |      0.889 |
| realworldqa |      144 | pdrop     | 0.894 |      0.861 |
| realworldqa |      144 | pool2d    | 0.742 |      0.667 |
| realworldqa |      144 | random    | 0.818 |      0.750 |
| realworldqa |      144 | visionzip | 0.833 |      0.806 |
| scienceqa   |       36 | dart      | 0.925 |      0.696 |
| scienceqa   |       36 | divprune  | 0.955 |      0.913 |
| scienceqa   |       36 | fastv     | 0.896 |      0.783 |
| scienceqa   |       36 | pdrop     | 0.955 |      0.783 |
| scienceqa   |       36 | pool2d    | 0.851 |      0.348 |
| scienceqa   |       36 | random    | 0.866 |      0.391 |
| scienceqa   |       36 | visionzip | 0.985 |      0.913 |
| scienceqa   |       64 | dart      | 0.970 |      0.957 |
| scienceqa   |       64 | divprune  | 0.940 |      0.870 |
| scienceqa   |       64 | fastv     | 0.910 |      0.826 |
| scienceqa   |       64 | pdrop     | 0.925 |      0.870 |
| scienceqa   |       64 | pool2d    | 0.896 |      0.478 |
| scienceqa   |       64 | random    | 0.955 |      0.696 |
| scienceqa   |       64 | visionzip | 0.970 |      0.957 |
| scienceqa   |      144 | dart      | 1.000 |      1.000 |
| scienceqa   |      144 | divprune  | 0.955 |      0.870 |
| scienceqa   |      144 | fastv     | 0.985 |      0.957 |
| scienceqa   |      144 | pdrop     | 1.000 |      0.957 |
| scienceqa   |      144 | pool2d    | 0.955 |      0.783 |
| scienceqa   |      144 | random    | 0.940 |      0.870 |
| scienceqa   |      144 | visionzip | 1.000 |      1.043 |
| seedbench   |       36 | dart      | 0.882 |      0.829 |
| seedbench   |       36 | divprune  | 0.824 |      0.780 |
| seedbench   |       36 | fastv     | 0.868 |      0.732 |
| seedbench   |       36 | pdrop     | 0.765 |      0.634 |
| seedbench   |       36 | pool2d    | 0.779 |      0.610 |
| seedbench   |       36 | random    | 0.794 |      0.634 |
| seedbench   |       36 | visionzip | 0.897 |      0.829 |
| seedbench   |       64 | dart      | 0.912 |      0.902 |
| seedbench   |       64 | divprune  | 0.868 |      0.805 |
| seedbench   |       64 | fastv     | 0.897 |      0.829 |
| seedbench   |       64 | pdrop     | 0.912 |      0.878 |
| seedbench   |       64 | pool2d    | 0.824 |      0.707 |
| seedbench   |       64 | random    | 0.853 |      0.732 |
| seedbench   |       64 | visionzip | 0.868 |      0.805 |
| seedbench   |      144 | dart      | 0.897 |      0.854 |
| seedbench   |      144 | divprune  | 0.897 |      0.878 |
| seedbench   |      144 | fastv     | 0.897 |      0.902 |
| seedbench   |      144 | pdrop     | 0.956 |      0.951 |
| seedbench   |      144 | pool2d    | 0.809 |      0.659 |
| seedbench   |      144 | random    | 0.941 |      0.902 |
| seedbench   |      144 | visionzip | 0.985 |      0.951 |
| textvqa     |       36 | dart      | 0.711 |      0.703 |
| textvqa     |       36 | divprune  | 0.842 |      0.838 |
| textvqa     |       36 | fastv     | 0.684 |      0.676 |
| textvqa     |       36 | pdrop     | 0.632 |      0.595 |
| textvqa     |       36 | pool2d    | 0.211 |      0.189 |
| textvqa     |       36 | random    | 0.368 |      0.351 |
| textvqa     |       36 | visionzip | 0.895 |      0.892 |
| textvqa     |       64 | dart      | 0.816 |      0.811 |
| textvqa     |       64 | divprune  | 0.816 |      0.811 |
| textvqa     |       64 | fastv     | 0.816 |      0.811 |
| textvqa     |       64 | pdrop     | 0.684 |      0.676 |
| textvqa     |       64 | pool2d    | 0.289 |      0.270 |
| textvqa     |       64 | random    | 0.395 |      0.378 |
| textvqa     |       64 | visionzip | 0.974 |      0.973 |
| textvqa     |      144 | dart      | 0.974 |      0.973 |
| textvqa     |      144 | divprune  | 0.842 |      0.838 |
| textvqa     |      144 | fastv     | 0.921 |      0.919 |
| textvqa     |      144 | pdrop     | 0.789 |      0.784 |
| textvqa     |      144 | pool2d    | 0.605 |      0.595 |
| textvqa     |      144 | random    | 0.526 |      0.514 |
| textvqa     |      144 | visionzip | 0.921 |      0.919 |
| vizwiz      |       36 | dart      | 1.130 |      0.867 |
| vizwiz      |       36 | divprune  | 1.217 |      0.933 |
| vizwiz      |       36 | fastv     | 1.087 |      0.933 |
| vizwiz      |       36 | pdrop     | 1.043 |      0.733 |
| vizwiz      |       36 | pool2d    | 1.087 |      0.533 |
| vizwiz      |       36 | random    | 1.174 |      0.733 |
| vizwiz      |       36 | visionzip | 1.196 |      1.067 |
| vizwiz      |       64 | dart      | 1.152 |      0.933 |
| vizwiz      |       64 | divprune  | 1.261 |      1.133 |
| vizwiz      |       64 | fastv     | 1.109 |      1.067 |
| vizwiz      |       64 | pdrop     | 1.065 |      0.800 |
| vizwiz      |       64 | pool2d    | 1.152 |      0.733 |
| vizwiz      |       64 | random    | 1.261 |      1.000 |
| vizwiz      |       64 | visionzip | 1.152 |      1.067 |
| vizwiz      |      144 | dart      | 1.130 |      1.067 |
| vizwiz      |      144 | divprune  | 1.217 |      1.067 |
| vizwiz      |      144 | fastv     | 1.000 |      0.933 |
| vizwiz      |      144 | pdrop     | 1.043 |      0.867 |
| vizwiz      |      144 | pool2d    | 1.065 |      0.733 |
| vizwiz      |      144 | random    | 1.196 |      1.000 |
| vizwiz      |      144 | visionzip | 1.065 |      0.933 |

### Mean retention over benchmarks (subset=all)

| method    |    36 |    64 |   144 |
|:----------|------:|------:|------:|
| dart      | 0.874 | 0.903 | 0.936 |
| divprune  | 0.919 | 0.942 | 0.949 |
| fastv     | 0.788 | 0.854 | 0.949 |
| pdrop     | 0.739 | 0.799 | 0.896 |
| pool2d    | 0.752 | 0.812 | 0.870 |
| random    | 0.817 | 0.841 | 0.912 |
| visionzip | 0.936 | 0.959 | 0.979 |

## 3. Rank change all -> nonblind (H3 main test)

| bench       |   budget |   kendall_tau |   tau_lo |   tau_hi |   reversed_pairs |   spread_all |   spread_nonblind | best_all   | best_nonblind   | in_rank_test   |
|:------------|---------:|--------------:|---------:|---------:|-----------------:|-------------:|------------------:|:-----------|:----------------|:---------------|
| ai2d        |      144 |         0.821 |   -0.466 |    0.821 |                0 |        0.050 |             0.074 | fastv      | fastv           | True           |
| ai2d        |       64 |         0.738 |    0.195 |    0.939 |                0 |        0.130 |             0.221 | visionzip  | visionzip       | True           |
| ai2d        |       36 |         0.976 |    0.195 |    0.976 |                0 |        0.150 |             0.250 | visionzip  | visionzip       | True           |
| chartqa     |      144 |         1.000 |   -0.313 |    0.890 |                0 |        0.030 |             0.034 | visionzip  | visionzip       | True           |
| chartqa     |       64 |         0.890 |   -0.116 |    0.895 |                0 |        0.060 |             0.067 | divprune   | divprune        | True           |
| chartqa     |       36 |         0.782 |   -0.324 |    0.838 |                0 |        0.040 |             0.045 | random     | divprune        | True           |
| gqa         |      144 |         0.651 |   -0.450 |    0.829 |                0 |        0.050 |             0.093 | divprune   | visionzip       | True           |
| gqa         |       64 |         0.781 |    0.000 |    0.937 |                0 |        0.120 |             0.213 | random     | random          | True           |
| gqa         |       36 |         0.769 |    0.293 |    0.950 |                0 |        0.130 |             0.213 | pool2d     | random          | True           |
| mmbench     |      144 |         0.813 |   -0.353 |    0.835 |                0 |        0.060 |             0.042 | random     | random          | True           |
| mmbench     |       64 |         0.821 |   -0.050 |    0.926 |                0 |        0.110 |             0.155 | divprune   | divprune        | True           |
| mmbench     |       36 |         0.905 |    0.524 |    1.000 |                0 |        0.220 |             0.296 | visionzip  | visionzip       | True           |
| mme         |      144 |         0.919 |   -0.301 |    0.893 |                0 |        0.060 |             0.073 | visionzip  | visionzip       | True           |
| mme         |       64 |         0.950 |    0.050 |    0.923 |                0 |        0.130 |             0.171 | random     | random          | True           |
| mme         |       36 |         0.975 |    0.100 |    0.950 |                0 |        0.130 |             0.183 | random     | random          | True           |
| mmstar      |      144 |         0.410 |   -0.514 |    0.781 |                0 |        0.060 |             0.085 | visionzip  | pdrop           | True           |
| mmstar      |       64 |         0.217 |   -0.616 |    0.704 |                0 |        0.060 |             0.049 | pool2d     | visionzip       | True           |
| mmstar      |       36 |         0.580 |   -0.448 |    0.828 |                0 |        0.080 |             0.098 | random     | divprune        | True           |
| ocrbench    |      144 |         1.000 |    0.441 |    0.976 |                0 |        0.110 |             0.110 | visionzip  | visionzip       | False          |
| ocrbench    |       64 |         1.000 |    0.500 |    0.976 |                0 |        0.140 |             0.140 | visionzip  | visionzip       | False          |
| ocrbench    |       36 |         1.000 |    0.450 |    0.964 |                0 |        0.120 |             0.120 | visionzip  | visionzip       | False          |
| pope        |      144 |         0.947 |    0.312 |    0.951 |                0 |        0.110 |             0.134 | pool2d     | pool2d          | True           |
| pope        |       64 |         1.000 |    0.439 |    0.976 |                0 |        0.190 |             0.256 | divprune   | divprune        | True           |
| pope        |       36 |         0.976 |    0.429 |    0.976 |                0 |        0.230 |             0.293 | pool2d     | divprune        | True           |
| realworldqa |      144 |         0.950 |   -0.025 |    0.923 |                0 |        0.110 |             0.129 | fastv      | dart            | True           |
| realworldqa |       64 |         0.976 |    0.098 |    0.925 |                0 |        0.110 |             0.157 | visionzip  | visionzip       | True           |
| realworldqa |       36 |         0.851 |    0.049 |    0.936 |                0 |        0.110 |             0.129 | visionzip  | visionzip       | True           |
| scienceqa   |      144 |         0.723 |   -0.400 |    0.827 |                0 |        0.040 |             0.118 | visionzip  | visionzip       | True           |
| scienceqa   |       64 |         0.667 |   -0.390 |    0.846 |                0 |        0.050 |             0.216 | visionzip  | visionzip       | True           |
| scienceqa   |       36 |         0.821 |   -0.107 |    0.925 |                0 |        0.090 |             0.255 | visionzip  | visionzip       | True           |
| seedbench   |      144 |         0.865 |    0.000 |    0.902 |                0 |        0.120 |             0.169 | visionzip  | visionzip       | True           |
| seedbench   |       64 |         0.975 |   -0.370 |    0.791 |                0 |        0.060 |             0.113 | pdrop      | dart            | True           |
| seedbench   |       36 |         0.751 |   -0.079 |    0.850 |                0 |        0.090 |             0.127 | visionzip  | visionzip       | True           |
| textvqa     |      144 |         1.000 |    0.450 |    0.976 |                0 |        0.170 |             0.173 | dart       | dart            | False          |
| textvqa     |       64 |         1.000 |    0.550 |    1.000 |                0 |        0.260 |             0.265 | visionzip  | visionzip       | False          |
| textvqa     |       36 |         1.000 |    0.619 |    1.000 |                0 |        0.260 |             0.265 | visionzip  | visionzip       | False          |
| vizwiz      |      144 |         0.513 |   -0.061 |    0.868 |                0 |        0.100 |             0.089 | divprune   | divprune        | True           |
| vizwiz      |       64 |         0.325 |   -0.205 |    0.825 |                0 |        0.090 |             0.107 | random     | divprune        | True           |
| vizwiz      |       36 |         0.410 |   -0.442 |    0.855 |                0 |        0.080 |             0.143 | divprune   | visionzip       | True           |

Benchmarks in the test: reversed significant pairs = 0; median tau = 0.821


## 4. Answer flips vs vanilla (H4)

| bench       | cond          |   acc_delta |   flip_rate |   gain |   loss |
|:------------|:--------------|------------:|------------:|-------:|-------:|
| ai2d        | dart_144      |      -0.040 |       0.210 |  0.070 |  0.110 |
| ai2d        | dart_36       |      -0.010 |       0.310 |  0.110 |  0.120 |
| ai2d        | dart_64       |      -0.070 |       0.310 |  0.080 |  0.150 |
| ai2d        | divprune_144  |      -0.020 |       0.230 |  0.050 |  0.070 |
| ai2d        | divprune_36   |       0.010 |       0.250 |  0.070 |  0.060 |
| ai2d        | divprune_64   |       0.010 |       0.240 |  0.080 |  0.070 |
| ai2d        | fastv_144     |       0.010 |       0.130 |  0.050 |  0.040 |
| ai2d        | fastv_36      |      -0.020 |       0.240 |  0.070 |  0.090 |
| ai2d        | fastv_64      |       0.030 |       0.180 |  0.080 |  0.050 |
| ai2d        | pdrop_144     |      -0.010 |       0.150 |  0.050 |  0.060 |
| ai2d        | pdrop_36      |      -0.040 |       0.280 |  0.080 |  0.120 |
| ai2d        | pdrop_64      |       0.030 |       0.230 |  0.110 |  0.080 |
| ai2d        | pool2d_144    |      -0.040 |       0.260 |  0.070 |  0.110 |
| ai2d        | pool2d_36     |      -0.100 |       0.290 |  0.040 |  0.140 |
| ai2d        | pool2d_64     |      -0.100 |       0.290 |  0.040 |  0.140 |
| ai2d        | random_144    |       0.000 |       0.190 |  0.050 |  0.050 |
| ai2d        | random_36     |      -0.070 |       0.270 |  0.060 |  0.130 |
| ai2d        | random_64     |      -0.030 |       0.280 |  0.070 |  0.100 |
| ai2d        | visionzip_144 |       0.000 |       0.200 |  0.040 |  0.040 |
| ai2d        | visionzip_36  |       0.050 |       0.280 |  0.110 |  0.060 |
| ai2d        | visionzip_64  |       0.030 |       0.240 |  0.080 |  0.050 |
| chartqa     | dart_144      |      -0.020 |       0.340 |  0.010 |  0.030 |
| chartqa     | dart_36       |       0.000 |       0.560 |  0.020 |  0.020 |
| chartqa     | dart_64       |       0.000 |       0.470 |  0.020 |  0.020 |
| chartqa     | divprune_144  |      -0.010 |       0.440 |  0.020 |  0.030 |
| chartqa     | divprune_36   |       0.000 |       0.660 |  0.050 |  0.050 |
| chartqa     | divprune_64   |       0.030 |       0.540 |  0.050 |  0.020 |
| chartqa     | fastv_144     |      -0.010 |       0.380 |  0.010 |  0.020 |
| chartqa     | fastv_36      |      -0.020 |       0.570 |  0.010 |  0.030 |
| chartqa     | fastv_64      |      -0.020 |       0.520 |  0.010 |  0.030 |
| chartqa     | pdrop_144     |      -0.020 |       0.480 |  0.010 |  0.030 |
| chartqa     | pdrop_36      |      -0.040 |       0.600 |  0.000 |  0.040 |
| chartqa     | pdrop_64      |      -0.030 |       0.570 |  0.010 |  0.040 |
| chartqa     | pool2d_144    |      -0.030 |       0.590 |  0.010 |  0.040 |
| chartqa     | pool2d_36     |       0.000 |       0.730 |  0.030 |  0.030 |
| chartqa     | pool2d_64     |       0.000 |       0.750 |  0.040 |  0.040 |
| chartqa     | random_144    |      -0.010 |       0.510 |  0.020 |  0.030 |
| chartqa     | random_36     |       0.000 |       0.650 |  0.040 |  0.040 |
| chartqa     | random_64     |      -0.030 |       0.540 |  0.010 |  0.040 |
| chartqa     | visionzip_144 |       0.000 |       0.370 |  0.020 |  0.020 |
| chartqa     | visionzip_36  |       0.000 |       0.630 |  0.040 |  0.040 |
| chartqa     | visionzip_64  |       0.010 |       0.570 |  0.040 |  0.030 |
| gqa         | dart_144      |      -0.080 |       0.220 |  0.020 |  0.100 |
| gqa         | dart_36       |      -0.210 |       0.390 |  0.020 |  0.230 |
| gqa         | dart_64       |      -0.140 |       0.300 |  0.020 |  0.160 |
| gqa         | divprune_144  |      -0.050 |       0.180 |  0.040 |  0.090 |
| gqa         | divprune_36   |      -0.120 |       0.260 |  0.030 |  0.150 |
| gqa         | divprune_64   |      -0.090 |       0.250 |  0.040 |  0.130 |
| gqa         | fastv_144     |      -0.080 |       0.250 |  0.060 |  0.140 |
| gqa         | fastv_36      |      -0.250 |       0.500 |  0.050 |  0.300 |
| gqa         | fastv_64      |      -0.180 |       0.430 |  0.070 |  0.250 |
| gqa         | pdrop_144     |      -0.100 |       0.290 |  0.050 |  0.150 |
| gqa         | pdrop_36      |      -0.230 |       0.510 |  0.050 |  0.280 |
| gqa         | pdrop_64      |      -0.190 |       0.410 |  0.050 |  0.240 |
| gqa         | pool2d_144    |      -0.100 |       0.170 |  0.010 |  0.110 |
| gqa         | pool2d_36     |      -0.120 |       0.280 |  0.030 |  0.150 |
| gqa         | pool2d_64     |      -0.110 |       0.250 |  0.030 |  0.140 |
| gqa         | random_144    |      -0.080 |       0.210 |  0.030 |  0.110 |
| gqa         | random_36     |      -0.130 |       0.270 |  0.010 |  0.140 |
| gqa         | random_64     |      -0.070 |       0.250 |  0.040 |  0.110 |
| gqa         | visionzip_144 |      -0.060 |       0.190 |  0.030 |  0.090 |
| gqa         | visionzip_36  |      -0.130 |       0.320 |  0.030 |  0.160 |
| gqa         | visionzip_64  |      -0.130 |       0.270 |  0.020 |  0.150 |
| mmbench     | dart_144      |       0.000 |       0.090 |  0.040 |  0.040 |
| mmbench     | dart_36       |      -0.030 |       0.200 |  0.060 |  0.090 |
| mmbench     | dart_64       |       0.010 |       0.120 |  0.050 |  0.040 |
| mmbench     | divprune_144  |       0.030 |       0.070 |  0.050 |  0.020 |
| mmbench     | divprune_36   |       0.030 |       0.160 |  0.090 |  0.060 |
| mmbench     | divprune_64   |       0.040 |       0.150 |  0.090 |  0.050 |
| mmbench     | fastv_144     |      -0.010 |       0.060 |  0.020 |  0.030 |
| mmbench     | fastv_36      |      -0.090 |       0.200 |  0.030 |  0.120 |
| mmbench     | fastv_64      |      -0.020 |       0.120 |  0.040 |  0.060 |
| mmbench     | pdrop_144     |      -0.010 |       0.060 |  0.020 |  0.030 |
| mmbench     | pdrop_36      |      -0.150 |       0.260 |  0.030 |  0.180 |
| mmbench     | pdrop_64      |      -0.030 |       0.140 |  0.040 |  0.070 |
| mmbench     | pool2d_144    |       0.010 |       0.150 |  0.070 |  0.060 |
| mmbench     | pool2d_36     |      -0.160 |       0.340 |  0.070 |  0.230 |
| mmbench     | pool2d_64     |      -0.070 |       0.260 |  0.080 |  0.150 |
| mmbench     | random_144    |       0.050 |       0.090 |  0.070 |  0.020 |
| mmbench     | random_36     |      -0.020 |       0.230 |  0.090 |  0.110 |
| mmbench     | random_64     |      -0.010 |       0.140 |  0.060 |  0.070 |
| mmbench     | visionzip_144 |       0.020 |       0.080 |  0.050 |  0.030 |
| mmbench     | visionzip_36  |       0.060 |       0.150 |  0.100 |  0.040 |
| mmbench     | visionzip_64  |       0.010 |       0.140 |  0.070 |  0.060 |
| mme         | dart_144      |      -0.100 |       0.220 |  0.020 |  0.120 |
| mme         | dart_36       |      -0.180 |       0.300 |  0.020 |  0.200 |
| mme         | dart_64       |      -0.130 |       0.270 |  0.010 |  0.140 |
| mme         | divprune_144  |      -0.070 |       0.170 |  0.010 |  0.080 |
| mme         | divprune_36   |      -0.130 |       0.300 |  0.030 |  0.160 |
| mme         | divprune_64   |      -0.110 |       0.240 |  0.020 |  0.130 |
| mme         | fastv_144     |      -0.060 |       0.100 |  0.000 |  0.060 |
| mme         | fastv_36      |      -0.160 |       0.330 |  0.050 |  0.210 |
| mme         | fastv_64      |      -0.110 |       0.210 |  0.030 |  0.140 |
| mme         | pdrop_144     |      -0.080 |       0.110 |  0.000 |  0.080 |
| mme         | pdrop_36      |      -0.240 |       0.370 |  0.040 |  0.280 |
| mme         | pdrop_64      |      -0.210 |       0.290 |  0.020 |  0.230 |
| mme         | pool2d_144    |      -0.120 |       0.350 |  0.050 |  0.170 |
| mme         | pool2d_36     |      -0.240 |       0.470 |  0.050 |  0.290 |
| mme         | pool2d_64     |      -0.180 |       0.380 |  0.050 |  0.230 |
| mme         | random_144    |      -0.100 |       0.240 |  0.020 |  0.120 |
| mme         | random_36     |      -0.110 |       0.450 |  0.060 |  0.170 |
| mme         | random_64     |      -0.080 |       0.270 |  0.050 |  0.130 |
| mme         | visionzip_144 |      -0.060 |       0.150 |  0.000 |  0.060 |
| mme         | visionzip_36  |      -0.120 |       0.280 |  0.050 |  0.170 |
| mme         | visionzip_64  |      -0.090 |       0.190 |  0.020 |  0.110 |
| mmstar      | dart_144      |      -0.030 |       0.190 |  0.040 |  0.070 |
| mmstar      | dart_36       |      -0.050 |       0.390 |  0.110 |  0.160 |
| mmstar      | dart_64       |      -0.060 |       0.270 |  0.040 |  0.100 |
| mmstar      | divprune_144  |       0.000 |       0.270 |  0.080 |  0.080 |
| mmstar      | divprune_36   |      -0.020 |       0.380 |  0.090 |  0.110 |
| mmstar      | divprune_64   |      -0.040 |       0.300 |  0.060 |  0.100 |
| mmstar      | fastv_144     |      -0.010 |       0.130 |  0.040 |  0.050 |
| mmstar      | fastv_36      |      -0.080 |       0.330 |  0.070 |  0.150 |
| mmstar      | fastv_64      |      -0.050 |       0.220 |  0.050 |  0.100 |
| mmstar      | pdrop_144     |       0.010 |       0.120 |  0.050 |  0.040 |
| mmstar      | pdrop_36      |      -0.090 |       0.340 |  0.070 |  0.160 |
| mmstar      | pdrop_64      |      -0.070 |       0.240 |  0.050 |  0.120 |
| mmstar      | pool2d_144    |      -0.010 |       0.500 |  0.110 |  0.120 |
| mmstar      | pool2d_36     |      -0.070 |       0.580 |  0.130 |  0.200 |
| mmstar      | pool2d_64     |      -0.010 |       0.550 |  0.140 |  0.150 |
| mmstar      | random_144    |       0.010 |       0.300 |  0.070 |  0.060 |
| mmstar      | random_36     |      -0.010 |       0.470 |  0.120 |  0.130 |
| mmstar      | random_64     |      -0.050 |       0.370 |  0.070 |  0.120 |
| mmstar      | visionzip_144 |       0.030 |       0.290 |  0.100 |  0.070 |
| mmstar      | visionzip_36  |      -0.070 |       0.360 |  0.030 |  0.100 |
| mmstar      | visionzip_64  |      -0.020 |       0.320 |  0.060 |  0.080 |
| ocrbench    | dart_144      |      -0.020 |       0.750 |  0.020 |  0.040 |
| ocrbench    | dart_36       |      -0.040 |       0.860 |  0.030 |  0.070 |
| ocrbench    | dart_64       |      -0.020 |       0.830 |  0.030 |  0.050 |
| ocrbench    | divprune_144  |      -0.040 |       0.730 |  0.000 |  0.040 |
| ocrbench    | divprune_36   |      -0.070 |       0.890 |  0.030 |  0.100 |
| ocrbench    | divprune_64   |      -0.070 |       0.860 |  0.010 |  0.080 |
| ocrbench    | fastv_144     |       0.000 |       0.680 |  0.030 |  0.030 |
| ocrbench    | fastv_36      |      -0.130 |       0.860 |  0.000 |  0.130 |
| ocrbench    | fastv_64      |      -0.110 |       0.840 |  0.000 |  0.110 |
| ocrbench    | pdrop_144     |      -0.110 |       0.790 |  0.010 |  0.120 |
| ocrbench    | pdrop_36      |      -0.160 |       0.910 |  0.010 |  0.170 |
| ocrbench    | pdrop_64      |      -0.160 |       0.880 |  0.000 |  0.160 |
| ocrbench    | pool2d_144    |      -0.060 |       0.840 |  0.010 |  0.070 |
| ocrbench    | pool2d_36     |      -0.150 |       0.940 |  0.000 |  0.150 |
| ocrbench    | pool2d_64     |      -0.110 |       0.910 |  0.010 |  0.120 |
| ocrbench    | random_144    |      -0.070 |       0.850 |  0.020 |  0.090 |
| ocrbench    | random_36     |      -0.140 |       0.950 |  0.010 |  0.150 |
| ocrbench    | random_64     |      -0.120 |       0.930 |  0.010 |  0.130 |
| ocrbench    | visionzip_144 |       0.000 |       0.680 |  0.020 |  0.020 |
| ocrbench    | visionzip_36  |      -0.040 |       0.870 |  0.010 |  0.050 |
| ocrbench    | visionzip_64  |      -0.020 |       0.820 |  0.020 |  0.040 |
| pope        | dart_144      |      -0.080 |       0.120 |  0.020 |  0.100 |
| pope        | dart_36       |      -0.130 |       0.190 |  0.030 |  0.160 |
| pope        | dart_64       |      -0.130 |       0.170 |  0.020 |  0.150 |
| pope        | divprune_144  |       0.010 |       0.070 |  0.040 |  0.030 |
| pope        | divprune_36   |      -0.040 |       0.100 |  0.030 |  0.070 |
| pope        | divprune_64   |      -0.020 |       0.100 |  0.040 |  0.060 |
| pope        | fastv_144     |      -0.070 |       0.110 |  0.020 |  0.090 |
| pope        | fastv_36      |      -0.250 |       0.310 |  0.030 |  0.280 |
| pope        | fastv_64      |      -0.210 |       0.230 |  0.010 |  0.220 |
| pope        | pdrop_144     |      -0.080 |       0.120 |  0.020 |  0.100 |
| pope        | pdrop_36      |      -0.270 |       0.350 |  0.040 |  0.310 |
| pope        | pdrop_64      |      -0.210 |       0.250 |  0.020 |  0.230 |
| pope        | pool2d_144    |       0.030 |       0.090 |  0.060 |  0.030 |
| pope        | pool2d_36     |      -0.040 |       0.160 |  0.060 |  0.100 |
| pope        | pool2d_64     |      -0.060 |       0.160 |  0.050 |  0.110 |
| pope        | random_144    |       0.010 |       0.090 |  0.050 |  0.040 |
| pope        | random_36     |      -0.060 |       0.120 |  0.030 |  0.090 |
| pope        | random_64     |      -0.030 |       0.090 |  0.030 |  0.060 |
| pope        | visionzip_144 |      -0.020 |       0.060 |  0.020 |  0.040 |
| pope        | visionzip_36  |      -0.090 |       0.130 |  0.020 |  0.110 |
| pope        | visionzip_64  |      -0.040 |       0.100 |  0.030 |  0.070 |
| realworldqa | dart_144      |      -0.060 |       0.190 |  0.050 |  0.110 |
| realworldqa | dart_36       |      -0.110 |       0.250 |  0.050 |  0.160 |
| realworldqa | dart_64       |      -0.110 |       0.220 |  0.040 |  0.150 |
| realworldqa | divprune_144  |      -0.100 |       0.230 |  0.050 |  0.150 |
| realworldqa | divprune_36   |      -0.090 |       0.240 |  0.060 |  0.150 |
| realworldqa | divprune_64   |      -0.090 |       0.270 |  0.080 |  0.170 |
| realworldqa | fastv_144     |      -0.060 |       0.150 |  0.030 |  0.090 |
| realworldqa | fastv_36      |      -0.150 |       0.290 |  0.050 |  0.200 |
| realworldqa | fastv_64      |      -0.110 |       0.220 |  0.030 |  0.140 |
| realworldqa | pdrop_144     |      -0.070 |       0.150 |  0.030 |  0.100 |
| realworldqa | pdrop_36      |      -0.130 |       0.290 |  0.060 |  0.190 |
| realworldqa | pdrop_64      |      -0.130 |       0.230 |  0.030 |  0.160 |
| realworldqa | pool2d_144    |      -0.170 |       0.300 |  0.050 |  0.220 |
| realworldqa | pool2d_36     |      -0.170 |       0.360 |  0.070 |  0.240 |
| realworldqa | pool2d_64     |      -0.180 |       0.340 |  0.060 |  0.240 |
| realworldqa | random_144    |      -0.120 |       0.230 |  0.030 |  0.150 |
| realworldqa | random_36     |      -0.180 |       0.340 |  0.060 |  0.240 |
| realworldqa | random_64     |      -0.170 |       0.320 |  0.050 |  0.220 |
| realworldqa | visionzip_144 |      -0.110 |       0.220 |  0.040 |  0.150 |
| realworldqa | visionzip_36  |      -0.070 |       0.270 |  0.080 |  0.150 |
| realworldqa | visionzip_64  |      -0.070 |       0.240 |  0.070 |  0.140 |
| scienceqa   | dart_144      |       0.000 |       0.090 |  0.040 |  0.040 |
| scienceqa   | dart_36       |      -0.050 |       0.180 |  0.040 |  0.090 |
| scienceqa   | dart_64       |      -0.020 |       0.130 |  0.040 |  0.060 |
| scienceqa   | divprune_144  |      -0.030 |       0.130 |  0.040 |  0.070 |
| scienceqa   | divprune_36   |      -0.030 |       0.160 |  0.040 |  0.070 |
| scienceqa   | divprune_64   |      -0.040 |       0.150 |  0.040 |  0.080 |
| scienceqa   | fastv_144     |      -0.010 |       0.050 |  0.010 |  0.020 |
| scienceqa   | fastv_36      |      -0.070 |       0.170 |  0.030 |  0.100 |
| scienceqa   | fastv_64      |      -0.060 |       0.110 |  0.010 |  0.070 |
| scienceqa   | pdrop_144     |       0.000 |       0.060 |  0.020 |  0.020 |
| scienceqa   | pdrop_36      |      -0.030 |       0.210 |  0.070 |  0.100 |
| scienceqa   | pdrop_64      |      -0.050 |       0.160 |  0.040 |  0.090 |
| scienceqa   | pool2d_144    |      -0.030 |       0.170 |  0.050 |  0.080 |
| scienceqa   | pool2d_36     |      -0.100 |       0.280 |  0.070 |  0.170 |
| scienceqa   | pool2d_64     |      -0.070 |       0.250 |  0.070 |  0.140 |
| scienceqa   | random_144    |      -0.040 |       0.200 |  0.050 |  0.090 |
| scienceqa   | random_36     |      -0.090 |       0.270 |  0.060 |  0.150 |
| scienceqa   | random_64     |      -0.030 |       0.240 |  0.070 |  0.100 |
| scienceqa   | visionzip_144 |       0.000 |       0.090 |  0.020 |  0.020 |
| scienceqa   | visionzip_36  |      -0.010 |       0.160 |  0.050 |  0.060 |
| scienceqa   | visionzip_64  |      -0.020 |       0.120 |  0.040 |  0.060 |
| seedbench   | dart_144      |      -0.070 |       0.210 |  0.040 |  0.110 |
| seedbench   | dart_36       |      -0.080 |       0.300 |  0.070 |  0.150 |
| seedbench   | dart_64       |      -0.060 |       0.310 |  0.080 |  0.140 |
| seedbench   | divprune_144  |      -0.070 |       0.160 |  0.030 |  0.100 |
| seedbench   | divprune_36   |      -0.120 |       0.350 |  0.080 |  0.200 |
| seedbench   | divprune_64   |      -0.090 |       0.210 |  0.040 |  0.130 |
| seedbench   | fastv_144     |      -0.070 |       0.210 |  0.040 |  0.110 |
| seedbench   | fastv_36      |      -0.090 |       0.370 |  0.100 |  0.190 |
| seedbench   | fastv_64      |      -0.070 |       0.300 |  0.070 |  0.140 |
| seedbench   | pdrop_144     |      -0.030 |       0.230 |  0.060 |  0.090 |
| seedbench   | pdrop_36      |      -0.160 |       0.430 |  0.090 |  0.250 |
| seedbench   | pdrop_64      |      -0.060 |       0.300 |  0.070 |  0.130 |
| seedbench   | pool2d_144    |      -0.130 |       0.250 |  0.040 |  0.170 |
| seedbench   | pool2d_36     |      -0.150 |       0.360 |  0.060 |  0.210 |
| seedbench   | pool2d_64     |      -0.120 |       0.340 |  0.070 |  0.190 |
| seedbench   | random_144    |      -0.040 |       0.150 |  0.050 |  0.090 |
| seedbench   | random_36     |      -0.140 |       0.300 |  0.040 |  0.180 |
| seedbench   | random_64     |      -0.100 |       0.250 |  0.050 |  0.150 |
| seedbench   | visionzip_144 |      -0.010 |       0.220 |  0.090 |  0.100 |
| seedbench   | visionzip_36  |      -0.070 |       0.330 |  0.090 |  0.160 |
| seedbench   | visionzip_64  |      -0.090 |       0.290 |  0.070 |  0.160 |
| textvqa     | dart_144      |      -0.010 |       0.300 |  0.020 |  0.030 |
| textvqa     | dart_36       |      -0.110 |       0.500 |  0.020 |  0.130 |
| textvqa     | dart_64       |      -0.070 |       0.410 |  0.020 |  0.090 |
| textvqa     | divprune_144  |      -0.060 |       0.350 |  0.030 |  0.090 |
| textvqa     | divprune_36   |      -0.060 |       0.460 |  0.040 |  0.100 |
| textvqa     | divprune_64   |      -0.070 |       0.440 |  0.040 |  0.110 |
| textvqa     | fastv_144     |      -0.030 |       0.300 |  0.010 |  0.040 |
| textvqa     | fastv_36      |      -0.120 |       0.490 |  0.020 |  0.140 |
| textvqa     | fastv_64      |      -0.070 |       0.440 |  0.020 |  0.090 |
| textvqa     | pdrop_144     |      -0.080 |       0.350 |  0.010 |  0.090 |
| textvqa     | pdrop_36      |      -0.140 |       0.630 |  0.040 |  0.180 |
| textvqa     | pdrop_64      |      -0.120 |       0.500 |  0.020 |  0.140 |
| textvqa     | pool2d_144    |      -0.150 |       0.610 |  0.040 |  0.190 |
| textvqa     | pool2d_36     |      -0.300 |       0.790 |  0.000 |  0.300 |
| textvqa     | pool2d_64     |      -0.270 |       0.790 |  0.010 |  0.280 |
| textvqa     | random_144    |      -0.180 |       0.600 |  0.020 |  0.200 |
| textvqa     | random_36     |      -0.240 |       0.710 |  0.010 |  0.250 |
| textvqa     | random_64     |      -0.230 |       0.680 |  0.020 |  0.250 |
| textvqa     | visionzip_144 |      -0.030 |       0.310 |  0.030 |  0.060 |
| textvqa     | visionzip_36  |      -0.040 |       0.380 |  0.050 |  0.090 |
| textvqa     | visionzip_64  |      -0.010 |       0.360 |  0.070 |  0.080 |
| vizwiz      | dart_144      |       0.060 |       0.120 |  0.070 |  0.010 |
| vizwiz      | dart_36       |       0.060 |       0.230 |  0.100 |  0.040 |
| vizwiz      | dart_64       |       0.070 |       0.190 |  0.100 |  0.030 |
| vizwiz      | divprune_144  |       0.100 |       0.180 |  0.110 |  0.010 |
| vizwiz      | divprune_36   |       0.100 |       0.210 |  0.120 |  0.020 |
| vizwiz      | divprune_64   |       0.120 |       0.220 |  0.130 |  0.010 |
| vizwiz      | fastv_144     |       0.000 |       0.080 |  0.020 |  0.020 |
| vizwiz      | fastv_36      |       0.040 |       0.240 |  0.090 |  0.050 |
| vizwiz      | fastv_64      |       0.050 |       0.190 |  0.080 |  0.030 |
| vizwiz      | pdrop_144     |       0.020 |       0.170 |  0.060 |  0.040 |
| vizwiz      | pdrop_36      |       0.020 |       0.300 |  0.100 |  0.080 |
| vizwiz      | pdrop_64      |       0.030 |       0.260 |  0.090 |  0.060 |
| vizwiz      | pool2d_144    |       0.030 |       0.230 |  0.100 |  0.070 |
| vizwiz      | pool2d_36     |       0.040 |       0.310 |  0.130 |  0.090 |
| vizwiz      | pool2d_64     |       0.070 |       0.290 |  0.140 |  0.070 |
| vizwiz      | random_144    |       0.090 |       0.190 |  0.110 |  0.020 |
| vizwiz      | random_36     |       0.080 |       0.260 |  0.120 |  0.040 |
| vizwiz      | random_64     |       0.120 |       0.250 |  0.150 |  0.030 |
| vizwiz      | visionzip_144 |       0.030 |       0.110 |  0.050 |  0.020 |
| vizwiz      | visionzip_36  |       0.090 |       0.240 |  0.120 |  0.030 |
| vizwiz      | visionzip_64  |       0.070 |       0.180 |  0.090 |  0.020 |

![acc all](figures/acc_all.png)

![acc nonblind](figures/acc_nonblind.png)

![acc difficult](figures/acc_difficult.png)

![tau](figures/rank_tau.png)