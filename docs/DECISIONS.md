# Architecture Decision Records (ADR)

Formato curto: Contexto → Decisão → Alternativas → Consequência.

## ADR-001 — Duas camadas (Tier A / Tier B)

**Contexto**: Necessidade de critérios quantitativos de aceite medidos de forma determinística e rápida em CI, ao mesmo tempo em que se deseja demonstração realista com PX4 SITL + Gazebo.

**Decisão**: Tier A = Python puro (numpy/scipy/pydantic) contendo *toda* a lógica de decisão. Tier B = adaptadores finos ROS 2 que apenas traduzem mensagens ↔ estruturas do core.

**Alternativas**: (1) Tudo em ROS 2 desde o início; (2) Simulação monólito em Gazebo.

**Consequência**: Testes de paridade obrigatórios. Falha do Tier B nunca bloqueia entrega do Tier A. Smoke e experimentos rodam em segundos/minutos no Colab/Codespaces.

## ADR-002 — Determinismo estrito

**Contexto**: Reprodutibilidade científica e debugging de comportamentos emergentes do enxame.

**Decisão**: `dt = 0.1 s` fixo, processamento por ID crescente, `SeedSequence.spawn` por componente, zero chamada a relógio de parede ou `random` global. Teste de hash SHA-256 do log de eventos.

**Alternativas**: Relógio de parede + seeds parciais.

**Consequência**: Duas execuções com a mesma seed produzem logs idênticos. Facilita testes de propriedade com Hypothesis.

## ADR-003 — Alocação padrão CBBA

**Contexto**: Necessidade de alocação distribuída robusta a partições e perda de pacotes.

**Decisão**: CBBA (Choi, Brunet & How, 2009) como algoritmo principal; auction e greedy como baselines; fallback automático para auction se CBBA não convergir em 10 s.

**Alternativas**: Somente leilão centralizado; market-based puro.

**Consequência**: Bundle size máximo L_t = 4. Tabela de resolução de conflitos implementada explicitamente. Testes de ausência de duplicatas após convergência.

## ADR-004 — Consenso raft_like + bully

**Contexto**: Failover de líder ≤ 10 s (O5) sob perda de pacotes.

**Decisão**: `raft_like` (termo, voto, heartbeat 1 Hz, timeout seeded 3.0–4.5 s) como padrão; `bully` (menor ID) como alternativa configurável. Em partição cada componente elege degraded_leader.

**Alternativas**: Somente bully; Paxos completo.

**Consequência**: Orçamento de tempo: detecção ≤ 3 s + eleição ≤ 3 s + sync ≤ 2 s. Testes com 100 seeds.

## ADR-005 — Log auditável com hash chain

**Contexto**: Rastreabilidade de comandos do operador e eventos de missão (requisito de pesquisa/ética).

**Decisão**: JSONL append-only; cada linha contém `prev_sha256`. Função `verify_audit_log()` valida a cadeia inteira.

**Alternativas**: Banco de dados com assinaturas; log simples sem integridade.

**Consequência**: Adulteração é detectável. Modo sombra registra mas não aplica comandos.

## ADR-006 — Versões ROS 2 / Gazebo / PX4

**Contexto**: Incompatibilidades frequentes entre stacks.

**Decisão**: Fixar em `docker/versions.env` e `docs/VERSIONS.md`. Ponto de partida: Ubuntu 22.04 + ROS 2 Humble + Gazebo Harmonic + PX4 v1.15.x. Tudo marcado VERIFY: e listado em UNVERIFIED.md até validação empírica.

**Consequência**: Tier A permanece independente. CI do Tier B só faz build + lint + launch_testing leve.

## ADR-007 — Um único formatador (ruff)

**Contexto**: Evitar conflito entre black e ruff-format.

**Decisão**: Usar exclusivamente `ruff format` (e `ruff check`). Removido black do pipeline.

**Consequência**: `make lint` e pre-commit usam apenas ruff. Configuração centralizada em pyproject.toml.


## ADR-008 — Sincronização Gossip por watermark confirmado

**Contexto**: O flood epidêmico reenviava todo o histórico para todos os peers, sem registrar o progresso individual de cada destinatário. Isso gerava tráfego redundante e não correspondia ao contrato documentado de sincronização a partir do watermark do receptor.

**Decisão**: Cada nó mantém watermarks de aplicação confirmados por peer e origem. Ao receber um lote, o destinatário envia uma confirmação com seus watermarks contíguos; o emissor retransmite apenas lotes posteriores ao watermark confirmado. Lotes da própria origem do peer não são enviados de volta a ele. Se o lote ou a confirmação se perder, o watermark não avança e o lote permanece elegível para retransmissão.

**Alternativas**: Flood completo em todo ciclo; estado de sincronização centralizado fora dos nós; ACK por lote individual.

**Consequência**: O mecanismo reduz retransmissões redundantes e recupera perdas por repetição idempotente. O modelo de ACK é simulado pelo NetworkSim e não representa ainda um protocolo de transporte distribuído em produção. Testes devem cobrir progresso independente por peer, perda de lote, perda de ACK, partições e convergência.


## ADR-009 — Dual-World state contracts (P2.0)

**Contexto**: O baseline mistura estado físico verdadeiro, estado estimado do agente e crenças probabilísticas locais. Essa mistura permite que código de agente ou planejador leia acidentalmente a posição verdadeira do drone ou o objeto `World`.

**Decisão**: Introduzir `PhysicalTruthState`, `AgentLocalState` e `BeliefSnapshot` como dataclasses congeladas. Vetores, probabilidades e coleções usam tuplas; a construção valida recursivamente tipos, comprimentos, valores numéricos finitos, limites de probabilidade e conteúdo dos estados/watermarks aninhados. `PhysicalTruthState` é reservado ao núcleo físico e à avaliação; agentes e planejadores devem consumir `AgentLocalState` e `BeliefSnapshot`.

**Allowlist temporária e escopo**: os sete módulos legados atualmente inventariados são `mission.py`, `drone.py`, `sensors.py`, `energy.py`, `planning/boustrophedon.py`, `planning/frontier.py` e `planning/sectors.py`. O scanner AST percorre esses arquivos também; cada entrada permite somente categorias específicas e documentadas de acoplamento legado, não a exclusão integral do arquivo. O scanner identifica imports diretos/alias de `swarm_core.world`, referências a `World`, acessos a atributos `.world`, imports de `PhysicalTruthState` e acessos a `drone.position`/equivalentes encadeados. A detecção AST é uma barreira estática direcionada, não uma prova formal contra reflexão ou aliases arbitrários.

**Consequência**: P2.0 cria contratos imutáveis e barreiras de regressão sem alterar a dinâmica, o fluxo de observações, o Gossip ou o EventLog. A allowlist deve ser reduzida conforme os módulos migram; sua ampliação exige justificativa. A existência dos contratos não significa que a arquitetura Dual-World já esteja integralmente migrada.


## ADR-010 — Per-agent local state estimation (P2.1)

**Contexto**: A migração Dual-World precisa impedir que componentes de agente dependam diretamente dos objetos físicos `Drone` e `World`. O primeiro corte deve criar uma fronteira local testável sem alterar ainda o loop da missão ou o modelo de sensores.

**Decisão**: Introduzir `LocalStateEstimator`, uma instância por agente que recebe somente posição reportada, timestamp e bateria reportada. A velocidade estimada é calculada por diferença finita entre amostras reportadas; a primeira amostra usa velocidade zero por ausência de histórico. Cada atualização produz um `AgentLocalState` imutável. Timestamps precisam ser estritamente crescentes; amostras inválidas não avançam o histórico.

**Limites**: O estimador não acessa `Drone`, `World`, posição física verdadeira, sensores ou rede. A posição reportada deve ser fornecida pelo adaptador chamador. A velocidade é uma estimativa simples por diferença finita, sem filtro ou modelo de incerteza. Esta etapa ainda não migra `MissionLoop`, planejamento, sensores ou Gossip para Dual-World.

**Consequência**: P2.1 começa com uma projeção local isolada e determinística, validada por testes unitários. A integração com o fluxo de telemetria e a substituição gradual dos acessos físicos serão etapas subsequentes, cada uma com testes de paridade antes de alterar o comportamento da missão.

## ADR-011 — Runtime bridge for agent-local telemetry (P2.1)

**Contexto**: O estimador local já existe, mas ainda não recebe amostras durante a execução de uma missão. É necessário ligar a telemetria reportada ao contrato local sem permitir que o adaptador leia diretamente os objetos físicos do simulador.

**Decisão**: Introduzir `AgentTelemetryAdapter`, que recebe uma mensagem `Point`, timestamp e bateria reportada, e delega a projeção ao `LocalStateEstimator`. O `MissionLoop` mantém uma instância por drone e atualiza `agent_local_states` no início (t=0) e após cada passo de dinâmica, usando `Drone.reported_position()`. O adaptador não importa nem acessa `Drone` ou `World`.

**Separação preservada**: A dinâmica e a simulação física continuam usando o estado verdadeiro. O modelo de sensores continua usando a pose física para simular onde o sensor realmente se encontra; os snapshots locais são uma representação separada, construída a partir do GPS reportado. Nesta etapa nenhum planejador, sensor, Gossip ou decisão de missão consome os snapshots locais.

**Consequência**: A telemetria local passa a existir no runtime, por agente e com histórico temporal independente, sem alterar RNG, eventos ou fluxo de missão. A paridade do EventLog e do resultado de missão deve ser verificada no Colab. A bateria ainda é fornecida pelo valor reportado atual do simulador, sem ruído ou atraso; o estimador de velocidade permanece uma diferença finita simples.



## ADR-012 — Agent-local perception input (P2.1)

**Contexto**: O modelo de sensores ainda recebia o objeto físico `Drone` e calculava footprint e distância diretamente a partir de `drone.position`. Isso permitia que a percepção do agente contornasse o contrato `AgentLocalState`, mesmo após a telemetria local passar a existir no runtime.

**Decisão**: Alterar `sense()` e `cells_in_footprint()` para receberem o snapshot imutável `AgentLocalState`. A geometria do footprint, altitude e distância das observações passa a usar exclusivamente `estimated_position_xyz_m`; a identidade e sequência do sensor usam `source_id`. O MissionLoop fornece o snapshot mais recente e também usa a posição estimada como contexto espacial para o envio ao Gossip.

**Limites**: `World` continua sendo o modelo ambiental usado para células livres, linha de visada, alvos e clutter. Esta separação evita acesso à pose física do drone pelo sensor, mas não transforma o ambiente simulado em mapa local independente nem remove o oráculo ambiental do simulador. A pose estimada deriva do GPS reportado e, portanto, pode alterar footprint, observações, cobertura e hash de eventos em relação ao baseline que usava posição verdadeira.

**Consequência**: A percepção passa a consumir o contrato local por agente, sem importar ou receber `Drone`. A validação deve demonstrar que o sensor responde à pose estimada, que o contrato é imutável, que o fluxo de missão termina e que os resultados permanecem determinísticos para uma mesma seed. A igualdade com o hash do baseline físico não é critério esperado para esta mudança de semântica.


## ADR-013 — Agent-local route-lane assignment (P2.1)

**Contexto**: O gerador boustrophedon produz uma rota geométrica global a partir do ambiente, enquanto a atribuição legada distribuía lanes intercaladas aos drones pela ordem de ID. A fronteira de percepção já consome `AgentLocalState`; o próximo passo é fazer a alocação inicial de lanes considerar a estimativa local de cada agente, sem introduzir acesso do planejador à pose física verdadeira.

**Decisão**: Manter a geometria e a ordem dos waypoints produzidos por `boustrophedon_waypoints`. Criar `assign_route_lanes`, que constrói as mesmas lanes intercaladas e associa cada lane ao agente com menor distância 3D entre sua posição estimada e o primeiro waypoint da lane. O matching é um greedy determinístico; empates são resolvidos por ID do agente e índice da lane. O `MissionLoop` fornece os snapshots mais recentes de `agent_local_states` quando inicia SEARCH.

**Limites**: A rota ainda é gerada usando `World` como modelo ambiental global; esta etapa não cria mapas locais, não altera a geometria de cobertura, não implementa replanejamento online e não garante uma atribuição globalmente ótima. Se houver mais agentes do que waypoints, preserva-se o fallback legado, que pode atribuir o mesmo waypoint a mais de um agente. A dinâmica física continua seguindo waypoints com o estado verdadeiro do simulador.

**Consequência**: A atribuição passa a depender de estimativas locais em vez da correspondência fixa ID→lane, com testes de determinismo, identidade, preservação de waypoints e fallback. A validação de missão deve comparar duas execuções com a mesma seed, verificar cobertura, conclusão, cadeia de eventos e métricas de rede; igualdade com hashes anteriores não é critério, pois a associação das lanes pode mudar o comportamento.


## ADR-014 — Immutable Agent-Local Belief Snapshots

**Status:** Accepted (implementation under validation)

Each `GossipNode` exposes its current local belief through an immutable
`BeliefSnapshot`. The snapshot contains the agent ID, caller-supplied
simulation timestamp, a tuple of cell probabilities, and sorted contiguous
application watermarks.

`GossipSwarm.belief_snapshots()` provides a deterministic, ID-keyed read-only
projection of all agent snapshots. The mutable `BeliefGrid` remains the
internal computational representation.

Bayesian batch application is delegated to `BeliefGrid.update_batch()` so
that the canonical update implementation is not duplicated in Gossip.

This change does not make `ObservationBatch` or `Observation` immutable,
does not change network payload ownership, and does not establish a
decentralized transport or consensus protocol. Gossip ordering, ACK,
watermark, and retransmission behavior remain unchanged.
