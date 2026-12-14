# Red LOS light on a fibre ONT

Roles: field_technician, team_lead

## When to use

The customer's ONT (the fibre modem) shows a red or flashing LOS light. LOS means "loss of signal": no light is reaching the ONT from the network, so the customer has no service at all.

## Safety

Never look into the end of a fibre cable or connector. The laser light is invisible and can damage your eyes. Keep dust caps on every connector you are not using.

## Steps

1. Ask whether other homes in the building lost service too. If several did, check for an open outage on the same network element before going further.
2. Check the patch cable between the wall socket and the ONT. It must be clicked in at both ends and must not be bent tighter than a coin.
3. Clean both connectors with a one-click fibre cleaner and reconnect them.
4. Measure the optical power at the wall socket with a power meter. A reading below -27 dBm points to a problem in the building or street cabling.
5. If the power is good at the socket but the LOS light stays red, replace the ONT.

## Escalation

If the power at the socket is too low, the fault is outside the home. Escalate to your team lead with the measured value and the socket location.