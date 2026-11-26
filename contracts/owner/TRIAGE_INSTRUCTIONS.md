Rank every project by expected value. Recommend commit, park or stop for each.
Support every reason and expected-value basis with fact references from the input and nothing else.
List anything you would want to rely on that is absent from the input under unrecorded_considerations; a nonempty list prevents recording this review.
Where a rule already on record decides a project's fate, cite it instead of recommending against it. Never invent a rule or treat a recommendation as an owner decision.
Return one JSON object, with no surrounding prose, of this shape:
{"review_id":"the input review id","input_sha256":"sha256 of input.json","reviewer":{"role":"principal","family":"fable"},"projects":[{"project_id":"id from input","rank":1,"expected_value":{"summary":"assessment","basis":["project/producer:kind"]},"recommendation":"commit","reasons":[{"text":"reason","evidence":["project/producer:kind"]}],"decision_rule":null,"what_would_change_it":"recorded condition"}],"unrecorded_considerations":[]}
Ranks must be exactly 1 through the project count. decision_rule may instead be {"path":"record path","sha256":"record hash","statement":"applicable rule"}; cite an existing input source. Park or stop requires recorded, non-stale evidence.
