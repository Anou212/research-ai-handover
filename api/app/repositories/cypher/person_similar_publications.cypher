// This program has been developed by students from the bachelor Computer Science at Utrecht
// University within the Software Project course.
// © Copyright Utrecht University (Department of Information and Computing Sciences)

// Vector similarity search scoped to publications linked to a specific person.
// Handles both direct person-root nodes and plain person nodes by resolving to person-root.
CALL db.index.vector.queryNodes($indexName, $searchK, $prompt_embedding)
YIELD node AS pub, score
MATCH (start:RicgraphNode {value: $entityId})
OPTIONAL MATCH (start)-[:LINKS_TO]-(pr:RicgraphNode {name: 'person-root'})
WITH pub, score,
     CASE WHEN start.name = 'person-root' THEN start ELSE pr END AS root
WHERE root IS NOT NULL AND EXISTS { (root)-[:LINKS_TO]-(pub) }
RETURN pub.value    AS doi,
       pub.comment  AS title,
       pub.year     AS year,
       pub.category AS category,
       pub.abstract AS abstract,
       score
ORDER BY score DESC
LIMIT $limit
