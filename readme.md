# NCAA Basketball Power Conference Performance Analysis


## Introduction

In the new age of college basketball, conferences are dissected down to
the molecular level. The Power 4 conferences (ACC, Big Ten, Big 12, and
SEC) are considered the best of the best, but is that label deserved?

This analysis asks whether this Power Conference label is a worthy patch
of distinction. Using team statistics and NCAA tournament results from
2013 to 2025 seasons, I answered the following questions:

1.  Do Power Conference teams actually perform better, and by how much?
    Who?
2.  What statistics best predict a deep tournament run, and does power
    conference status add anything beyond them?
3.  How does the SEC compare to the other power conferences?

## Data

I found my dataset on Kaggle, which contains basketball statistics about
college basketball teams and their season performance in the NCAA
tournament. I downloaded the dataset and imported it into my Python
environment using the pandas library. It has 4,249 rows and 24 columns,
which includes team data from the 2013 through 2025 Division I seasons,
excluding the 2020 Covid-19 season (no postseason data available).

There is data for the new 2026 season, but I will only be using data for
complete seasons.

The 2021 season was a delayed start season due to Covid-19. But I will
include it because it still had a postseason, and the rules set in place
to ensure a team’s eligibility for the tournament.

``` python
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import seaborn as sns
```

``` python
cbb = pd.read_csv("C:/Users/miamm/Downloads/cbb.csv")
cbb

cbb.columns
```

    Index(['TEAM', 'CONF', 'G', 'W', 'ADJOE', 'ADJDE', 'BARTHAG', 'EFG_O', 'EFG_D',
           'TOR', 'TORD', 'ORB', 'DRB', 'FTR', 'FTRD', '2P_O', '2P_D', '3P_O',
           '3P_D', 'ADJ_T', 'WAB', 'POSTSEASON', 'SEED', 'YEAR'],
          dtype='str')

## Methods

Each row in the dataset represents one team in one season. The raw file
has 4,249 rows covering the 2013 to 2025 seasons, excluding the 2020
season. I kept the 2021 season, though it was a delayed start season due
to Covid-19, because it still had a postseason.

Blank postseason values (N/A or NA) were filled with ‘Missed’. Team
seasons that fit the ‘Missed’ category’s seed variable were left blank,
since they did not participate in the tournament.\
I also changed some labels to confirm that they were consistent, like
the independent “conference” variable. I dropped 2021 Southern Utah and
2024 McNeese State from the dataset because their games won was greater
than their number of games played.

Being that I am interested in the relationship between a team’s Power
Conference status and performance, I created a column that will indicate
whether a team is in a Power Conference or not. It will also take into
account for the conference realignment that took place starting in 2025,
erasing the Power 5 status of the Pac-12.

To compare groups, I ran a regression of each statistic (power
conference or not, and SEC or not). The coefficient is the difference in
group averages, and its p-value tests whether that difference is zero,
which is equivalent to a two-sample t-test. I treated p \< 0.05 as
statistically significant. For tournament results, I calculated
correlations between team statistics and rounds won, compared average
rounds won within seed groups, and fit a regression of rounds won on
offensive and defensive efficiency and power conference status.

``` python
cbb['POSTSEASON'] = cbb['POSTSEASON'].astype('object').fillna("Missed")
cbb['SEED'] = cbb['SEED'].fillna("Missed")

cbb['CONF'] = cbb['CONF'].replace({"ind": "Ind", "Ind": "Ind"})

cbb = cbb[cbb["W"] <= cbb["G"]]
```

    C:\Users\miamm\AppData\Local\Temp\ipykernel_35340\1294163435.py:2: Pandas4Warning: 'str' is not supported as a fill value for float64 dtype. In a future version, calling fillna with an incompatible value will raise. Explicitly cast to a common dtype before filling.
      cbb['SEED'] = cbb['SEED'].fillna("Missed")

``` python
cbb["POSTSEASON"] = cbb["POSTSEASON"].fillna("Missed")

cbb["SEED"] = pd.to_numeric(cbb["SEED"], errors="coerce")
```

``` python
power = ['ACC', 'B10', 'B12', 'SEC']
cbb['POWERCONF'] = cbb['CONF'].isin(power) | ((cbb['CONF'] == 'P12') & (cbb['YEAR'] <= 2024))
cbb['POWERCONF'] = cbb['POWERCONF'].map({True: "Yes", False: "No"})
```

``` python
print(cbb.shape)                         
print(cbb["SEED"].dtype)                 
print(cbb["SEED"].isna().sum())          
print(cbb["POSTSEASON"].value_counts().head())
print(cbb["POWERCONF"].value_counts())
```

    (4247, 25)
    float64
    3432
    POSTSEASON
    Missed    3432
    R64        383
    R32        192
    S16         96
    E8          48
    Name: count, dtype: int64
    POWERCONF
    No     3467
    Yes     780
    Name: count, dtype: int64

## Results

### Do Power Conference teams actually perform better, and by how much? Who?

Here I will look at the ADJOE (adjusted offensive efficiency), ADJDE
(adjusted defensive efficiency), BARTHAG (power rating), W (wins), EFG_O
(effective field goal percentage shot), 3P_O (3 point percentage shot),
2P_O (2 point percentage shot), and ORB (offensive rebound rate) to
compare the averages of these values for power conference teams to
non-power conference teams.

``` python
cbb['power'] = (cbb['POWERCONF'] == 'Yes').astype(int)

cols = ['ADJOE', 'ADJDE', 'BARTHAG', 'W', 'EFG_O', '3P_O', '2P_O', 'ORB']

rows = []
for col in cols:
    model = sm.OLS(cbb[col], sm.add_constant(cbb['power'])).fit()
    p = model.pvalues['power']
    rows.append({
        "Statistic": col,
        "Power Conf Mean": cbb[cbb['power'] == 1][col].mean(),
        "Non-Power Conf Mean": cbb[cbb['power'] == 0][col].mean(),
        "Difference": model.params['power'],
        "P-Value": "<0.001" if p < 0.001 else round(p, 3),
        "Statistical Significance": "Yes" if p < 0.05 else "No"
    })

summary = pd.DataFrame(rows).set_index("Statistic").round(2)
summary
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | Power Conf Mean | Non-Power Conf Mean | Difference | P-Value | Statistical Significance |
|----|----|----|----|----|----|
| Statistic |  |  |  |  |  |
| ADJOE | 111.13 | 101.93 | 9.20 | \<0.001 | Yes |
| ADJDE | 96.97 | 105.12 | -8.15 | \<0.001 | Yes |
| BARTHAG | 0.79 | 0.43 | 0.37 | \<0.001 | Yes |
| W | 19.65 | 15.39 | 4.26 | \<0.001 | Yes |
| EFG_O | 50.85 | 49.81 | 1.03 | \<0.001 | Yes |
| 3P_O | 34.53 | 34.00 | 0.53 | \<0.001 | Yes |
| 2P_O | 50.34 | 49.15 | 1.18 | \<0.001 | Yes |
| ORB | 31.05 | 28.91 | 2.14 | \<0.001 | Yes |

</div>

``` python
percentage = summary['Difference'] / summary['Non-Power Conf Mean'] * 100

sns.barplot(x=percentage, y=percentage.index)
plt.xlabel('Percentage Difference (Power vs. Non-Power Conference)')
plt.title('How much better do Power Conference teams perform on average?')
plt.show()
```

![](readme_files/figure-commonmark/cell-9-output-1.png)

- Adjusted offensive efficiency (ADJOE): Power conference teams have a
  9.20 point higher ADJOE on average than non-power conference teams.
- Adjusted defensive efficiency (ADJDE): Power conference teams have an
  8.15 point lower ADJDE on average than non-power conference teams,
  meaning they are better defensively.
- Power rating (BARTHAG): Power conference teams are about 37 percentage
  points more likely to beat an average D1 team than non-power
  conference teams.
- Wins (W): Power conference teams average approximately 4 more wins
  than non-power conference teams.
- Effective field goal percentage shot (EFG_O): Power conference teams
  have a 1.03 percentage point higher effective field goal percentage on
  average than non-power conference teams.
- 3 point percentage shot (3P_O): Power conference teams have a 0.53
  percentage point higher 3 point percentage on average than non-power
  conference teams.
- 2 point percentage shot (2P_O): Power conference teams have a 1.18
  percentage point higher 2 point percentage on average than non-power
  conference teams.
- Offensive rebound rate (ORB): Power conference teams have a 2.14
  percentage point higher offensive rebound rate on average than
  non-power conference teams.

All of these differences are statistically significant. The largest gaps
are in offensive and defensive efficiencies (ADJOE and ADJDE) and
overall rating (BARTHAG).

To see who performs best, I rank team-seasons by ADJOE (points scored
per 100 possessions, adjusted for schedule strength). I’ll look at the
top 10 offenses overall and then the top 10 among non-power conference
teams.

``` python
best = cbb.sort_values("ADJOE", ascending=False)
best[['TEAM', 'YEAR', 'CONF', 'W', 'G', 'ADJOE','POSTSEASON', 'POWERCONF']].head(10)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|      | TEAM         | YEAR | CONF | W   | G   | ADJOE | POSTSEASON | POWERCONF |
|------|--------------|------|------|-----|-----|-------|------------|-----------|
| 3886 | Duke         | 2025 | ACC  | 35  | 39  | 130.6 | F4         | Yes       |
| 1    | Wisconsin    | 2015 | B10  | 36  | 40  | 129.1 | 2ND        | Yes       |
| 11   | Villanova    | 2018 | BE   | 36  | 40  | 128.4 | Champions  | No        |
| 3888 | Florida      | 2025 | SEC  | 36  | 40  | 127.8 | Champions  | Yes       |
| 3887 | Auburn       | 2025 | SEC  | 32  | 38  | 127.7 | F4         | Yes       |
| 3889 | Alabama      | 2025 | SEC  | 28  | 37  | 127.7 | E8         | Yes       |
| 3524 | Connecticut  | 2024 | BE   | 31  | 34  | 127.1 | Champions  | No        |
| 2195 | Oklahoma St. | 2017 | B12  | 20  | 32  | 126.8 | R64        | Yes       |
| 3898 | BYU          | 2025 | B12  | 26  | 36  | 126.8 | S16        | Yes       |
| 3525 | Purdue       | 2024 | B10  | 29  | 33  | 126.2 | 2ND        | Yes       |

</div>

We see that the team with the highest offensive efficiency in this
dataset is 2025 Duke, with an ADJOE of 130.6 as well as 35 wins,
finishing their season with a loss in the Final 4. They are a power
conference team.

There are 2 non-power conference teams in this top 10, but these teams’
conference’s status is typically up to the interpretation of the public.
Villanova and UConn are traditionally considered “blue blood” programs,
but since they are in the Big East, they are not considered a Power 4
Conference team.

The Big East’s status as a power conference is debated, and many fans do
not consider it one, though it is a basketball-centric conference whose
teams have historically been successful in the NCAA tournament.

Top 10 non-power conference teams ADJOE:

``` python
nonpower = cbb[cbb['POWERCONF'] == 'No']

nonpowerbest = nonpower.sort_values("ADJOE", ascending=False)
nonpowerbest[['TEAM', 'YEAR', 'CONF', 'W', 'G', 'ADJOE','POSTSEASON', 'POWERCONF']].head(10)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|      | TEAM        | YEAR | CONF | W   | G   | ADJOE | POSTSEASON | POWERCONF |
|------|-------------|------|------|-----|-----|-------|------------|-----------|
| 11   | Villanova   | 2018 | BE   | 36  | 40  | 128.4 | Champions  | No        |
| 3524 | Connecticut | 2024 | BE   | 31  | 34  | 127.1 | Champions  | No        |
| 2458 | Gonzaga     | 2021 | WCC  | 26  | 26  | 125.4 | 2ND        | No        |
| 2118 | Creighton   | 2014 | BE   | 27  | 35  | 125.2 | R32        | No        |
| 3892 | Gonzaga     | 2025 | WCC  | 26  | 35  | 124.8 | R32        | No        |
| 33   | Gonzaga     | 2019 | WCC  | 33  | 37  | 123.4 | E8         | No        |
| 3169 | Gonzaga     | 2023 | WCC  | 31  | 36  | 123.2 | E8         | No        |
| 10   | Villanova   | 2016 | BE   | 35  | 40  | 123.1 | Champions  | No        |
| 2077 | Villanova   | 2017 | BE   | 32  | 36  | 122.2 | R32        | No        |
| 2073 | Villanova   | 2015 | BE   | 33  | 36  | 121.9 | R32        | No        |

</div>

Extra context: Average ADJOE for entire dataset: 103.6

``` python
cbb['ADJOE'].mean().round(1)
```

    np.float64(103.6)

6 out of the 10 most efficient non-power conference offenses belong to
the Big East conference: Villanova (4), UConn (1), and Creighton (1).
The other 4 are all Gonzaga, a member of the West Coast Conference.
Gonzaga is not generally considered a blue blood, but they have a
historically strong basketball program.

2018 Villanova has the most efficient offense among non-power conference
teams in this dataset, with an ADJOE of 128.4 and 36 wins. They won the
National Championship that year.

There is a 2.2 point difference between the most efficient non-power
conference offense (2018 Villanova) and the most efficient power
conference offense (2025 Duke). Compared with the dataset average ADJOE
of 103.6, Duke is 27.0 points higher and Villanova is 24.8 points
higher. That means each of these offenses would score about 25 to 27
more points per 100 possessions than the average Division I team.

Overall, it is clear that power conference teams perform better than
non-power conference teams. They are approximately 9 points better
offensively, 8 points better defensively, and they average around 4 more
wins per season. Their average power rating is 0.79, and 0.43 for
non-power, which typically makes a power conference team the hard
favorite against the average Division I school. The differences in
shooting percentages are much smaller, only about 0.5 to 1.2 points.

However, power conference membership is not a guarantee of being good.
UConn, Villanova, and Gonzaga, who play in the Big East and West Coast
Conference, produced some of the most efficient offenses in this
dataset.

2025 Duke and 2018 Villanova were notably successful in their respective
postseasons, but I do find it interesting that the lower ADJOE is the
team with the National Championship. Could it be a sign of the times
(2018 vs. 2025) of the game advancing towards being reliant on higher
scoring, or were the 2018 Wildcats making up for the “lower” offensive
efficiency in other ways?

### What statistics best predict a deep tournament run, and does power conference status add anything beyond them?

To measure a deep run in the NCAA tournament, I converted tournament
teams’ postseason results into the number of rounds won.

Each team’s score is the number of games it won in the main bracket,
from 0 (lost its first game) to 6 (national champion). A team that wins
its Round of 64 game and loses in the Round of 32 scores 1.

I’ll find the correlation between each team statistic and their rounds
won. From part 1, I found that power conference teams are better on the
same statistics than non-power, so now I will find whether power
conference status matters by itself. I will first compare power and
non-power teams in the same seed groups, then test whether power
conference status still matters once offensive and defensive efficiency
are accounted for in a model.

``` python
tournament_round = {'R68': 0, 'R64': 0, 'R32': 1, 'S16': 2, 'E8': 3, 'F4': 4, '2ND': 5, 'Champions': 6}

tournament = cbb[cbb['SEED'].notna()].copy()
tournament['roundswon'] = tournament['POSTSEASON'].map(tournament_round)
tournament['roundswon'].value_counts().sort_index()
```

    roundswon
    0    431
    1    192
    2     96
    3     48
    4     24
    5     12
    6     12
    Name: count, dtype: int64

Here we see the number of teams that have participated in NCAA
tournaments, and their outcomes by round. There are 815 total, and 431
lose their first game. After the Round of 32, the count is cut in half.
(12 champions in the ‘6’ category, representing the 12 seasons I kept)

``` python
stats = ['ADJOE', 'ADJDE', 'BARTHAG', 'WAB', 'EFG_O', 'EFG_D', 'TOR', 'TORD', 'ORB', 'DRB', 'FTR', 'FTRD', '2P_O', '2P_D', '3P_O', '3P_D', 'ADJ_T']

tournament[stats + ['roundswon']].corr()['roundswon'].drop('roundswon').sort_values(ascending=False).round(2)
```

    WAB        0.55
    ADJOE      0.51
    BARTHAG    0.46
    EFG_O      0.23
    2P_O       0.21
    ORB        0.20
    3P_O       0.14
    TORD       0.02
    ADJ_T     -0.03
    DRB       -0.03
    FTR       -0.07
    FTRD      -0.14
    3P_D      -0.16
    TOR       -0.19
    2P_D      -0.21
    EFG_D     -0.25
    ADJDE     -0.42
    Name: roundswon, dtype: float64

Some notable values from this output are wins above the bubble (0.55),
offensive efficiency (0.51), and power rating (0.46) have the strongest
positive relationships to rounds won. Defensive efficiency (-0.42) has
the strongest negative relationship to rounds won. This being a negative
value is good, because it indicates fewer points being allowed by the
defense.

Something interesting is that the defensive turnover rate (TORD), or how
often a defense forces turnovers, has the smallest relationship to
rounds won (0.02). Forcing turnovers does not seem to translate into
advancing as much as I would have anticipated.

``` python
tournament.groupby('POWERCONF')['roundswon'].agg(['count', 'mean']).round(2)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|           | count | mean |
|-----------|-------|------|
| POWERCONF |       |      |
| No        | 451   | 0.54 |
| Yes       | 364   | 1.41 |

</div>

Of the 815 teams, 364 are power conference members (44.7%). For the NCAA
basketball tournament, all 31, before 2025 32, conference tournament
champions receive an automatic bid. Being that there are only 4, then 5,
power conferences, it would make sense that there are more non-power
teams. Power conference teams average 1.41 rounds won compared to the
non-power teams’ 0.54 rounds won.

``` python
tournament['seed'] = pd.cut(tournament['SEED'], [0, 4, 8, 12, 16], 
labels=['1-4', '5-8', '9-12', '13-16'])

tournament.groupby(['seed', 'POWERCONF'], observed = True)['roundswon'].agg(['count', 'mean']).round(2)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

<table class="dataframe" data-quarto-postprocess="true" data-border="1">
<thead>
<tr style="text-align: right;">
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th">count</th>
<th data-quarto-table-cell-role="th">mean</th>
</tr>
<tr>
<th data-quarto-table-cell-role="th">seed</th>
<th data-quarto-table-cell-role="th">POWERCONF</th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="2" data-quarto-table-cell-role="th"
data-valign="top">1-4</td>
<td data-quarto-table-cell-role="th">No</td>
<td>41</td>
<td>2.41</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">Yes</td>
<td>151</td>
<td>2.17</td>
</tr>
<tr>
<td rowspan="2" data-quarto-table-cell-role="th"
data-valign="top">5-8</td>
<td data-quarto-table-cell-role="th">No</td>
<td>76</td>
<td>0.83</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">Yes</td>
<td>116</td>
<td>0.96</td>
</tr>
<tr>
<td rowspan="2" data-quarto-table-cell-role="th"
data-valign="top">9-12</td>
<td data-quarto-table-cell-role="th">No</td>
<td>117</td>
<td>0.44</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">Yes</td>
<td>97</td>
<td>0.76</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">13-16</td>
<td data-quarto-table-cell-role="th">No</td>
<td>217</td>
<td>0.13</td>
</tr>
</tbody>
</table>

</div>

``` python
sns.barplot(data = tournament, x = 'seed', y = 'roundswon', hue = 'POWERCONF', hue_order= ['Yes', 'No'])
plt.xlabel('Tournament Seed Group')
plt.ylabel('Average Rounds Won')
plt.title('Performance by Seed and Power Conference Status')
plt.show()
```

![](readme_files/figure-commonmark/cell-17-output-1.png)

After grouping teams by seed, the gap that we saw previously of average
rounds won between power and non-power has dwindled.

- For the 1-4 seeds, we see that non-power seeds have advanced further,
  edging out the power conference teams (2.41 rounds to 2.17). Though,
  there are more than 3 times the amount of power conference teams than
  non-power in that seed group.
- Among the 5-8 seeds, there are significantly more power conference
  teams than non-power (116 to 76). For this seed group the power teams
  do average more rounds won, though it is close (0.96 rounds to 0.83)
- The 9-12 seeds have the closest number of power (97) and non-power
  conference teams (117), but power conference teams still win about
  0.32 more rounds on average. (0.76 rounds to 0.44)
- For the 13-16 seeds, it is solely made up of non-power conference
  teams. This group of 217 averaged only 0.13 rounds won. This group
  does have to play the top 1-4 seeds as their first round.

Since teams with the same seed were judged by a selection committee to
be similar in strength, the shrinking gap suggests that power conference
teams go further mostly because they tend to be stronger, therefore
earning better seeds

To test both questions together, I will predict rounds won from ADJOE,
ADJDE, and power conference in one model.

``` python
import statsmodels.formula.api as smf

tournament['power'] = (tournament['POWERCONF'] == 'Yes').astype(int)

alone = smf.ols('roundswon ~ power', data = tournament).fit()
combined = smf.ols('roundswon ~ ADJOE + ADJDE + power', data = tournament).fit()

print(alone.summary().tables[1])
print(combined.summary().tables[1])
```

    ==============================================================================
                     coef    std err          t      P>|t|      [0.025      0.975]
    ------------------------------------------------------------------------------
    Intercept      0.5388      0.059      9.155      0.000       0.423       0.654
    power          0.8705      0.088      9.885      0.000       0.698       1.043
    ==============================================================================
    ==============================================================================
                     coef    std err          t      P>|t|      [0.025      0.975]
    ------------------------------------------------------------------------------
    Intercept     -1.4189      1.098     -1.293      0.197      -3.573       0.736
    ADJOE          0.0854      0.007     12.979      0.000       0.072       0.098
    ADJDE         -0.0743      0.008     -9.727      0.000      -0.089      -0.059
    power          0.0095      0.091      0.105      0.917      -0.169       0.188
    ==============================================================================

``` python
correlation = tournament[stats + ['roundswon']].corr()['roundswon'].drop('roundswon').sort_values(ascending=False).round(2)

sns.barplot(x=correlation, y=correlation.index)
plt.xlabel('Correlation with Rounds Won')
plt.title('Which statistics best predict a deep tournament run?')
plt.show()
```

![](readme_files/figure-commonmark/cell-19-output-1.png)

Based on the model’s output, conference on its own is associated with
about 0.87 more rounds won. But once ADJOE and ADJDE are added to the
model, conference drops to 0.01 rounds, with a p-value of 0.917.

Each additional point of offensive efficiency is associated with about
0.09 more rounds won, and each point lower of defensive efficiency is
0.07 more rounds won. Both of these are statistically significant (p \<
0.001).

This means power conference teams advance further because they are more
efficient on offense and defense, not because of their conference.

The results show an association, but not a proof of cause. Rounds won is
a rough numeric scale, so the model is an estimate.

### How does the SEC compare to the other power conferences?

I chose the South Eastern Conference because of their reputation for
aggressive play and physicality. I want to see if this reputation is
true, and if so, how much more aggressive they are than the other power
conferences. I also spent my undergraduate years at the University of
Tennessee, whose basketball program has been hailed as a defensive
powerhouse. So, I have a personal interest in this conference.

To find this, I will compare the SEC’s average performance on the same
statistics as part 1 to the other power conferences. I will be able to
see the difference in performance between the SEC and the other power
conferences, as well as its significance.

``` python
powerteams = cbb[cbb['POWERCONF'] == 'Yes'].copy()
powerteams['sec'] = (powerteams['CONF'] == 'SEC').astype(int)

stats = ['ADJOE', 'ADJDE', 'BARTHAG', 'WAB', 'EFG_O', 'EFG_D', 'TOR', 'TORD', 'ORB', 'DRB', 'FTR', 'FTRD', '2P_O', '2P_D', '3P_O', '3P_D', 'ADJ_T'] 
#same as part 2

rows = []
for col in stats:
    model = sm.OLS(powerteams[col], sm.add_constant(powerteams['sec'])).fit()
    p = model.pvalues['sec']
    rows.append({
        "Statistic": col,
        "SEC Mean": powerteams[powerteams['sec'] == 1][col].mean(),
        "Other Power Mean":powerteams[powerteams['sec']==0][col].mean(),
        "Difference": model.params['sec'],
        "P-Value": "<0.001" if p < 0.001 else round(p, 3),
        "Statistical Significance": "Yes" if p < 0.05 else "No"
    })

pd.DataFrame(rows).set_index("Statistic").round(2).sort_values(by="Difference", ascending=False)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | SEC Mean | Other Power Mean | Difference | P-Value | Statistical Significance |
|----|----|----|----|----|----|
| Statistic |  |  |  |  |  |
| FTRD | 35.09 | 31.74 | 3.35 | \<0.001 | Yes |
| FTR | 37.06 | 34.12 | 2.94 | \<0.001 | Yes |
| ORB | 32.32 | 30.70 | 1.62 | \<0.001 | Yes |
| DRB | 30.45 | 28.98 | 1.47 | \<0.001 | Yes |
| TORD | 18.93 | 18.12 | 0.81 | \<0.001 | Yes |
| TOR | 18.21 | 17.46 | 0.75 | \<0.001 | Yes |
| ADJ_T | 68.08 | 67.42 | 0.66 | 0.009 | Yes |
| BARTHAG | 0.79 | 0.80 | -0.01 | 0.527 | No |
| ADJDE | 96.90 | 96.99 | -0.09 | 0.816 | No |
| 2P_D | 47.61 | 47.85 | -0.24 | 0.356 | No |
| WAB | -0.57 | -0.29 | -0.28 | 0.55 | No |
| 2P_O | 50.11 | 50.40 | -0.29 | 0.275 | No |
| EFG_D | 48.25 | 48.77 | -0.52 | 0.016 | Yes |
| ADJOE | 110.69 | 111.25 | -0.57 | 0.303 | No |
| 3P_D | 32.97 | 33.65 | -0.69 | \<0.001 | Yes |
| EFG_O | 50.23 | 51.02 | -0.79 | 0.001 | Yes |
| 3P_O | 33.66 | 34.77 | -1.11 | \<0.001 | Yes |

</div>

``` python
sectable = pd.DataFrame(rows).set_index("Statistic").round(2).sort_values(by="Difference", ascending=False)

sns.barplot(x=sectable['Difference'], y=sectable.index, color = '#FF8200')
plt.xlabel('Difference (SEC from Other Power Conferences)')
plt.title('How does the SEC compare to the other power conferences?')
plt.show()
```

![](readme_files/figure-commonmark/cell-21-output-1.png)

- Power Rating: SEC vs. Other power conferences’ power ratings are
  nearly identical, with the SEC being only 0.01 points lower on
  average. This is not statistically significant (p = 0.527).
- Rebounding: SEC teams rebound on both offense and defense better than
  other power conference teams (Offense +1.62, Defense +1.47). Both
  rebounding variables are statistically significant (p \< 0.001).
- Free throw rate allowed and free throw rate: SEC teams have a higher
  average in both of these categories (FTRD +3.35, FTR +2.94), both are
  statistically significant (p \< 0.001). This means that SEC teams are
  fouling more and getting to the free throw line more than other power
  conference teams.
- Turnovers committed and forced turnovers: SEC teams have a higher
  average in both of these categories (TORD +0.81, TOR +0.75), both are
  statistically significant (p \< 0.001). This means that SEC teams are
  turning the ball over more and forcing more turnovers than other power
  conference teams.
- Efficiencies: SEC teams are slightly better on defense (-0.09), but
  slightly worse on offense (-0.57). Neither of these are statistically
  significant (p = 0.816, p = 0.303).
- Tempo: SEC teams play at a slightly faster pace than other power
  conference teams (+0.66 average possessions per 40 minutes). This is
  statistically significant (p = 0.009).
- Field goal shooting: SEC teams shoot slightly worse than other power
  conference teams on 2 point shots (-0.29, p = 0.275), 3 point shots
  (-1.11). Only 3 point shooting is statistically significant (p \<
  0.001).
- Defensive field goal shooting: Opponents shoot slightly worse against
  the SEC (3 pointers -0.69, p \< 0.001, effective field goal shooting
  -0.52, p = 0.016).

From looking at the data, I can see that the SEC’s reputation for a more
aggressive playstyle than other power conference teams is justified.
They are fouling and turning the ball over more, but in turn they are
getting to the free throw line more. They are also rebounding better
than other power conference teams, which creates opportunities.

## Discussion

Power conference teams do perform better on average.

They scored 9 more points of offensive efficiency, allowed 8 fewer
points of defensive efficiency, a power rating of .79 versus 0.43, and
averaged 4 more wins than non-power conference teams. Though, this is a
reflection of the fact that they are better teams, not that they are in
a power conference. 2025 Duke has the highest offensive efficiency in
the dataset, but 2018 Villanova, a non-power conference team, won the
national championship with the 3rd highest offensive efficiency overall,
and the highest for a non-power conference team.

After looking at teams within the same seed, the gap in average rounds
won between power and non-power conference teams shrinks. Once offensive
and defensive efficiency are accounted for, power conference status
plummets from 0.87 rounds to approximately 0.01.

There are numerous strong non-power conference teams, like Villanova,
UConn, and Gonzaga. They have some of the most efficient offenses in
this dataset, and half of the national championships in this dataset
were won by non-power conference teams. They’re not a traditional power
conference team, but they are either “blue bloods” or have historically
strong basketball programs.

The SEC’s reputation for aggressive, hard basketball is relatively true.
On average, SEC teams shoot more free throws, commit more fouls, rebound
more, and play faster. But, they do not have a better power rating, and
are not more efficient offensively or defensively than other power
conference teams. They are more aggressive, but not necessarily better.

There are several limitations to this analysis. The results are a
product of association, not causation. My Power 4 definition leaves out
the Big East Conference, and counts the Pac-12 through 2024. The 2020
season was excluded because of Covid-19, but 2021 was kept though it was
a delayed start season because it had a postseason.
